# -*- coding: utf-8 -*-
"""model_crypt.py — 模型加密：把 .onnx 加密成 .onnx.dat，运行时**解密到内存**交给 onnxruntime。

为什么要做这件事
----------------
Nuitka `--onefile` 的机制是：启动时把 `--include-data-dir` 里的东西**解到
%TEMP%\\onefile_xxx\\ 下**，再按原来的相对路径去读。
也就是说程序运行期间 `best.onnx` 就是磁盘上的一个**明文文件** ——
谁都能打开临时目录把模型拷走。加壳解决不了这个问题（数据总得解压到某处才能读）。

加密之后：明文模型**全程不落盘**，直接从内存喂给 onnxruntime
（`InferenceSession(path_or_bytes)` 本来就支持 bytes），拷临时目录再也拿不到模型。

密码学说明（不自己造算法）
--------------------------
* **密钥流**：SHAKE-128（NIST 标准 XOF）。seed = enc_key || nonce，
  一次性生成任意长度密钥流，再和明文 XOR —— 这就是标准的流密码用法。
* **完整性**：BLAKE2b 带密钥做 MAC（encrypt-then-MAC）。
  **先验签、再解密**，别人改了文件会直接报错，而不是把程序搞崩。
* 只用标准库（`hashlib`）+ `numpy` 做 XOR，**不依赖任何第三方加密库**
  （实测这台机器上 cryptography / pycryptodome 都没装）。
* 性能：SHAKE 一次吐 64KB 密钥流，36MB 的模型约 560 次调用 → 毫秒级，
  只在加载模型时跑一次，对推理零影响。

两种密钥来源
------------
1. **本地部署密钥**：通过环境变量 HALCYON_MODEL_KEY_HEX 提供。
2. **卡密服务器下发**（更强）：验证成功后服务器在 `ok|...` 里多带一个 `mk=<hex>` 字段，
   客户端拿它当密钥。配上"发布包里只有服务器密钥能解开的模型"，
   没有有效卡密就**根本解不出模型**。
   解析规则见 `license_key_from_payload()`。

文件格式（MAENC1）
------------------
    b"MAENC1"        6 字节魔数
    nonce           16 字节随机数
    mac             32 字节 BLAKE2b(ciphertext, key=mac_key)
    ciphertext      明文长度
"""
import hashlib
import hmac
import os
import sys
import time

MAGIC = b"MAENC1"
NONCE_LEN = 16
MAC_LEN = 32
_KS_CHUNK = 65536          # 一次生成 64KB 密钥流（SHAKE 是 XOF，可以一次吐很多）

try:
    import numpy as np
except Exception:                                    # pragma: no cover
    np = None

# Deployment keys are supplied at runtime.

# ============================================================================
# ★★ 2026-10-17：密钥状态必须**进程级共享**，不能用模块级全局变量。
#
#   踩过的真坑（行为验证抓出来的，不是猜的）：
#     全项目有两种导入方式 —— ceshi_latest 里曾经用
#         sys.path.insert(0, "...\\vision_module"); import model_crypt
#     而 yolo_detector 用
#         from . import model_crypt
#     这两种写法会得到**两个不同的模块对象**，`_LICENSE_KEY` 各存一份。
#     结果：主程序把服务器下发的 mk 密钥设进 A 对象，真正解模型的 B 对象
#     读到的还是 None，于是**静默回退内置密钥** —— mk 功能看着写了，
#     实际从来没生效过（之所以没人发现，是因为模型本来也是内置密钥加密的）。
#
#   所以密钥状态放在 sys 上的一个共享字典里：不管 model_crypt 被以几个
#   不同的模块名加载，大家读写的都是同一份状态。
# ============================================================================
def _state():
    st = getattr(sys, "_maple_model_key_state", None)
    if st is None:
        st = {
            "key": None,          # 服务器下发的模型密钥（bytes）
            "expires_at": None,   # 绝对过期时间（unix 秒）；None = 不过期
            "enforce": False,     # 是否强制"只能服务器下发"
        }
        sys._maple_model_key_state = st
    return st


def set_enforce_server_key(flag=True):
    """发布版在启动时打开它（见 ceshi_latest.py 的防护加固段）。

    ★ 前提（务必先做，否则程序会起不来）：模型必须已经用【服务器密钥】
      重新加密过（D:\\maple_ai\\encrypt_models.py 传服务器密钥重跑一遍），
      并且服务端在卡密返回里带上 mk=<hex>。
      如果模型还是内置密钥加密的，打开这个开关会让所有模型都解不开。
    默认关闭，避免误伤现有发布包。
    """
    st = _state()
    st["enforce"] = bool(flag)
    return st["enforce"]


def enforce_server_key():
    return bool(_state().get("enforce"))


def embedded_key():
    """Read the deployment model and manifest key from the environment."""
    encoded = os.environ.get("HALCYON_MODEL_KEY_HEX", "").strip()
    try:
        key = bytes.fromhex(encoded)
    except ValueError as exc:
        raise ValueError("HALCYON_MODEL_KEY_HEX must contain 32 bytes in hex") from exc
    if len(key) != 32:
        raise ValueError("HALCYON_MODEL_KEY_HEX must contain 32 bytes in hex")
    return key


def manifest_key():
    """完整性清单（guard.dat）专用密钥 —— 就是内置密钥。

    ★★ 2026-10-17 决定（方案 A）：**内置密钥从此只为完整性清单存在，不再用于模型。**
       模型走 current_key()：服务器下发的密钥优先，开了强制模式就只认服务器密钥。

    为什么清单不能用 current_key()：
      清单是**构建期**用内置密钥加密的（那时候还没有服务器密钥）。
      如果校验时用 current_key()，那么一旦服务器密钥到位，
      清单会被拿服务器密钥去解 -> MAC 不过 -> 完整性校验静默失效。
      这就是"两个密钥各管一件事"的意思：模型密钥会变，清单密钥永远不变。

    安全性说明（别误解）：清单的加密只是"防顺手改"，不是密码学保证 ——
      内置密钥就在客户端里，能挖出来。真正的防线是"改 dll 要同时改代码"，
      以及可选的服务端 RSA 签名清单（见交接文档第十节）。
    """
    return embedded_key()


def set_license_key(k, ttl_s=None, expires_at=None, now=None):
    """由卡密服务器下发模型密钥。传 None/空 表示清掉（退回内置密钥）。

    ★ 2026-10-17 新增有效期支持（服务端可选，不带就照旧永不过期）：
        ttl_s      : 相对有效期（秒），服务端 mk_ttl=<秒>
        expires_at : 绝对过期时间（unix 秒），服务端 mk_exp=<unix秒>，优先于 ttl_s
        now        : 测试用，注入"当前时间"

    设计意图：心跳每次成功都会调本函数，所以只要服务端给个
    mk_ttl（比如 3 倍心跳间隔），心跳一停密钥就过期 —— 这是"心跳下发密钥"
    真正比"心跳返回 OK"强的地方：补掉判断也变不出密钥。
    """
    st = _state()
    try:
        if not k:
            st["key"] = None
            st["expires_at"] = None
            return None
        key = _decode_key(k)
        st["key"] = key
        if key is None:
            st["expires_at"] = None
            return None
        if expires_at is not None:
            st["expires_at"] = float(expires_at)
        elif ttl_s is not None:
            base = float(now) if now is not None else time.time()
            st["expires_at"] = base + float(ttl_s)
        else:
            st["expires_at"] = None          # 服务端没给有效期 -> 不过期
        return key
    except Exception:
        st["key"] = None
        st["expires_at"] = None
        return None


def clear_license_key():
    """主动丢弃服务器密钥（卡密被服务端判死、或响应里不再带 mk 时调）。

    ★ 注意：丢弃之后 current_key() 会退回内置密钥（未开强制模式时），
      所以这个动作**永远不会让现有发布包出问题**。
    """
    return set_license_key(None)


def license_key_expired(now=None):
    """密钥是否已过期。没有密钥时返回 False（那是"没有"，不是"过期"）。"""
    st = _state()
    if st.get("key") is None or st.get("expires_at") is None:
        return False
    try:
        base = float(now) if now is not None else time.time()
        return base >= float(st["expires_at"])
    except Exception:
        return False


def license_key_ttl_left(now=None):
    """还剩多少秒过期；没有密钥或不过期返回 None。"""
    st = _state()
    if st.get("key") is None or st.get("expires_at") is None:
        return None
    try:
        base = float(now) if now is not None else time.time()
        return max(0.0, float(st["expires_at"]) - base)
    except Exception:
        return None


def current_key():
    """当前用来解模型的密钥：**服务器下发优先**，没有才用内置。

    ★ 2026-10-17 防护加固两点：
      1) 强制模式（set_enforce_server_key(True)）下**不再回退内置密钥**，
         返回 None —— 调用方会得到"解不开"，而不是静默用内置密钥把模型解开。
         这样"拷走解压目录"也得不到可用模型。
      2) 服务器密钥**过期即丢弃**（不留在内存里继续用），然后按
         "没有服务器密钥"处理。
    """
    st = _state()
    key = st.get("key")
    if key:
        if license_key_expired():
            clear_license_key()
        else:
            return key
    if st.get("enforce"):
        return None
    return embedded_key()


def key_state():
    """给日志/诊断用：当前密钥来源与剩余有效期。"""
    st = _state()
    has = st.get("key") is not None
    if has:
        src = "server"
    elif st.get("enforce"):
        src = "none(enforced)"
    else:
        src = "embedded"
    left = license_key_ttl_left()
    return {"source": src, "has_license_key": has,
            "enforce_server_key": bool(st.get("enforce")),
            "ttl_left_s": None if left is None else round(left, 1),
            "expires_at": st.get("expires_at")}


def has_license_key():
    return _state().get("key") is not None


# ============================================================================
# ★★ 2026-10-17：模型加载守卫 —— "必须有有效卡密才能用模型"
#
#   强制模式（set_enforce_server_key(True)）下：没有服务器密钥就**不允许加载模型**，
#   调用方必须明确失败，**绝对不能回退明文 .onnx**。
#   为什么这条是决定性的：只要还允许明文回退，攻击者拿到任何一份明文模型
#   （自己 dump 的、别人给的、旧版本里的）往 models\ 里一放就绕过了整套密钥机制 ——
#   服务端下发密钥就白做了。
# ============================================================================
def model_loading_allowed():
    """模型能不能加载。非强制模式恒 True（老发布包行为不变）。"""
    if not _state().get("enforce"):
        return True
    return current_key() is not None      # current_key 会顺手丢弃已过期的密钥


def model_key_error_message(path=None):
    """强制模式下密钥缺失时的统一文案（给日志/界面用，别只写"模型不存在"）。"""
    st = key_state()
    msg = ("模型密钥未下发或已过期，无法解密模型（需要有效卡密）"
           "；当前密钥来源=%s" % st.get("source"))
    if path:
        msg += "；模型=%s" % path
    return msg


# ---------------------------------------------------------------------------
# 按机器包装模型密钥（让服务端下发的密钥"换台机器就作废"）
#
#   ★ 为什么需要：如果服务端直接把模型主密钥 mk 明文下发，那么
#     在绑定机器上抓到一次 mk，就能拿到**任意机器**上用 —— 卡密的机器绑定形同虚设。
#     包一层 (机器码 + 卡密) 之后：
#       · 绑定机器的卡密：服务端只对那台机器下发 -> 别处既过不了验证也解不开；
#       · 不绑定的卡密：任意机器申请都下发，但那台机器自己就能解 -> 相当于只要有效卡密；
#       · 抓到那一串东西换台机器 -> 解不开（因为它依赖那台机器的机器码）。
#
#   ★ 能防什么、不能防什么（别误解）：
#     能防：把响应里的密钥串拿走、换机器用；把密钥串分享给别人。
#     不能防：**在绑定机器上**从内存里读出明文密钥/明文模型的人 ——
#             那要靠逐用户加密模型才能改善，不在本方案范围。
#     另外机器码是 MAC 派生（可伪造），所以这是"抬高门槛"，不是密码学保证。
# ---------------------------------------------------------------------------
_MACHINE_WRAP_LABEL = b"maple-mk-machine-v1"
_MACHINE_MAC_LABEL = b"maple-mk-machine-mac-v1"


def _machine_keystream(machine_code, card, salt, nonce, n):
    out = bytearray()
    ctr = 0
    base = b"%s|%s|%s|%s" % (str(machine_code or "").encode("utf-8", "ignore"),
                            str(card or "").encode("utf-8", "ignore"),
                            bytes(salt or b""), bytes(nonce or b""))
    while len(out) < n:
        h = hashlib.sha256()
        h.update(_MACHINE_WRAP_LABEL)
        h.update(base)
        h.update(ctr.to_bytes(4, "big"))
        out += h.digest()
        ctr += 1
    return bytes(out[:n])


def _machine_mac_key(machine_code, card, salt, nonce):
    h = hashlib.sha256()
    h.update(_MACHINE_MAC_LABEL)
    h.update(b"%s|%s|%s|%s" % (str(machine_code or "").encode("utf-8", "ignore"),
                              str(card or "").encode("utf-8", "ignore"),
                              bytes(salt or b""), bytes(nonce or b"")))
    return h.digest()


def _seal(plain, ks_fn, mac_fn):
    """通用封装：nonce(16) + 密文 + MAC(32)。ks_fn(nonce)->掩码流，mac_fn(nonce)->MAC密钥。"""
    import os as _os
    nonce = _os.urandom(16)
    ct = bytes(a ^ b for a, b in zip(plain, ks_fn(nonce)))
    mac = hmac.new(mac_fn(nonce), ct, hashlib.sha256).digest()
    return nonce + ct + mac


def _open(blob, ks_fn, mac_fn):
    """通用解包。**MAC 不过就返回 None** —— 这是关键：没有它，XOR 永远"能解开"，

    换机器只会解出一堆垃圾并把垃圾当密钥用（2026-10-17 行为验证抓到的）。
    ★ 注意 MAC 密钥是客户端可算的，所以它的作用是"格式校验/错误检测"，
      不是密码学防线；真正的门在服务端（不给未绑定的机器下发）。
    """
    try:
        if not blob or len(blob) < 16 + 32 + 1:
            return None
        nonce, ct, mac = blob[:16], blob[16:-32], blob[-32:]
        want = hmac.new(mac_fn(nonce), ct, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, want):
            return None
        return bytes(a ^ b for a, b in zip(ct, ks_fn(nonce)))
    except Exception:
        return None


def wrap_key_for_machine(key=None, machine_code="", card="", salt=b""):
    """把密钥按 (机器码 + 卡密) 包成 base64。服务端侧等价实现见交接文档 5.8 节。"""
    try:
        import base64
        k = key if key is not None else _state().get("key")
        if not k:
            return None
        blob = _seal(k,
                     lambda n: _machine_keystream(machine_code, card, salt, n, len(k)),
                     lambda n: _machine_mac_key(machine_code, card, salt, n))
        return base64.b64encode(blob).decode("ascii")
    except Exception:
        return None


def unwrap_key_for_machine(token, machine_code="", card="", salt=b""):
    """客户端侧解包 mkw。**换机器/换卡密 => MAC 不过 => 返回 None**。"""
    try:
        import base64
        if not token:
            return None
        blob = base64.b64decode(str(token))
        return _open(blob,
                     lambda n: _machine_keystream(machine_code, card, salt, n, len(blob) - 48),
                     lambda n: _machine_mac_key(machine_code, card, salt, n))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 把模型密钥传给子进程（过测谎 runner）
#
#   ★ 为什么需要：过测谎是**独立进程**，它自己也要解 lie_pass\models\best_rot.onnx.dat。
#     如果模型改成用服务器密钥加密，主程序必须把密钥交给它，否则过测谎直接坏。
#     主程序启动 runner 时带 --mk <b64>，用"父子共享口令 + 时间戳"包一层。
#
#   ★ 这不是强加密（口令在可执行文件里），目的很明确：
#     别让密钥**以明文出现在命令行**、进程列表和日志里。
#     真要挖，进程内存里还是拿得到 —— 这点不吹。
# ---------------------------------------------------------------------------
def _child_keystream(secret, ts, label, nonce, n):
    out = bytearray()
    ctr = 0
    while len(out) < n:
        h = hashlib.sha256()
        h.update(bytes(label))
        h.update(str(int(ts)).encode())
        h.update(bytes(nonce or b""))
        h.update(ctr.to_bytes(4, "big"))
        out += hmac.new(bytes(secret), h.digest(), hashlib.sha256).digest()
        ctr += 1
    return bytes(out[:n])


def _child_mac_key(secret, ts, label, nonce):
    h = hashlib.sha256()
    h.update(b"maple-mk-child-mac-v1")
    h.update(bytes(secret))
    h.update(str(int(ts)).encode())
    h.update(bytes(label))
    h.update(bytes(nonce or b""))
    return h.digest()


def wrap_key_for_child(key=None, secret=b"", ts=0, label=b"mk"):
    """把密钥包成 base64 字符串，便于通过 --mk 传给子进程。失败返回 None。"""
    try:
        import base64
        k = key if key is not None else (_state().get("key"))
        if not k:
            return None
        blob = _seal(k,
                     lambda n: _child_keystream(secret, ts, label, n, len(k)),
                     lambda n: _child_mac_key(secret, ts, label, n))
        return base64.b64encode(blob).decode("ascii")
    except Exception:
        return None


def unwrap_key_from_child(token, secret=b"", ts=0, label=b"mk"):
    """子进程侧解包 --mk。

    ★ 2026-10-17：加了 MAC，所以**时间戳/口令不对会明确返回 None**，
      而不是解出一堆垃圾密钥（老写法只 XOR，永远"解得开"）。
    """
    try:
        import base64
        if not token:
            return None
        blob = base64.b64decode(str(token))
        return _open(blob,
                     lambda n: _child_keystream(secret, ts, label, n, len(blob) - 48),
                     lambda n: _child_mac_key(secret, ts, label, n))
    except Exception:
        return None


def _decode_key(k):
    """把服务器给的密钥统一成 bytes（接受 hex / base64 / 原始字符串）。"""
    if isinstance(k, (bytes, bytearray)):
        return bytes(k)
    s = str(k).strip()
    if not s:
        return None
    # 先当十六进制（偶数长度、全是 0-9a-f）
    t = s.strip().replace("-", "").replace(" ", "")
    if len(t) >= 32 and len(t) % 2 == 0:
        try:
            return bytes.fromhex(t)
        except Exception:
            pass
    import base64
    for dec in (base64.b64decode,):
        try:
            b = dec(s, validate=False)
            if len(b) >= 16:
                return b
        except Exception:
            pass
    return s.encode("utf-8")


def _derive(key):
    """从主密钥派生出 (加密密钥, MAC密钥)，两把互相独立。"""
    if isinstance(key, str):
        key = key.encode("utf-8")
    ek = hashlib.blake2b(key, digest_size=32, person=b"maenc-v1").digest()
    mk = hashlib.blake2b(key, digest_size=32, person=b"mamac-v1").digest()
    return ek, mk


def _keystream(ek, nonce, n):
    """用 SHAKE-128 生成 n 字节密钥流（分块，每块换一个计数器）。

    ★ 坑：`shake.digest(k)` **每次都是从 XOF 输出开头取 k 字节**，
      反复调用拿到的是同一段，不是"接着往下流"。
      所以分块取密钥流时，必须每块换一个不同的输入（这里加 8 字节计数器），
      否则每 64KB 密钥流都会重复一遍 —— 那是很严重的密码学错误
      （同一段密钥流复用会泄漏明文结构）。
    """
    out = bytearray()
    got = 0
    ctr = 0
    while got < n:
        want = min(_KS_CHUNK, n - got)
        h = hashlib.shake_128(ek + nonce + ctr.to_bytes(8, "big"))
        out += h.digest(want)
        got += want
        ctr += 1
    return bytes(out)


def _xor(data, ks):
    if np is not None:
        a = np.frombuffer(data, dtype=np.uint8)
        b = np.frombuffer(ks, dtype=np.uint8)
        return (a ^ b).tobytes()
    return bytes(x ^ y for x, y in zip(data, ks))


def is_encrypted_blob(blob):
    return bool(blob) and blob[:len(MAGIC)] == MAGIC


def is_encrypted_file(path):
    try:
        with open(path, "rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except Exception:
        return False


def encrypt_bytes(data, key=None):
    """加密：返回 MAENC1 格式的字节串。"""
    key = key or current_key()
    ek, mk = _derive(key)
    nonce = os.urandom(NONCE_LEN)
    ct = _xor(bytes(data), _keystream(ek, nonce, len(data)))
    mac = hashlib.blake2b(ct, key=mk, digest_size=MAC_LEN).digest()
    return MAGIC + nonce + mac + ct


def decrypt_bytes(blob, key=None):
    """解密：先验 MAC 再解。任何异常都返回 None（调用方好回退）。"""
    try:
        blob = bytes(blob)
    except Exception:
        return None
    if not is_encrypted_blob(blob):
        return None                      # 不是加密文件（当明文处理，交给调用方）
    try:
        ek, mk = _derive(key or current_key())
        off = len(MAGIC)
        nonce = blob[off:off + NONCE_LEN]
        mac = blob[off + NONCE_LEN:off + NONCE_LEN + MAC_LEN]
        ct = blob[off + NONCE_LEN + MAC_LEN:]
        want = hashlib.blake2b(ct, key=mk, digest_size=MAC_LEN).digest()
        if not hmac.compare_digest(want, mac):
            return None                  # 密钥不对 / 文件被改过
        return _xor(ct, _keystream(ek, nonce, len(ct)))
    except Exception:
        return None


def encrypt_file(src, dst, key=None):
    with open(src, "rb") as f:
        data = f.read()
    blob = encrypt_bytes(data, key)
    with open(dst, "wb") as f:
        f.write(blob)
    return len(blob)


def load_model_bytes(path, key=None):
    """按路径读模型，自动识别"加密的 .dat"和"明文 .onnx"。

    返回 (bytes, 是否加密)。读不到返回 (None, False)。
    """
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except Exception:
        return None, False
    if is_encrypted_blob(blob):
        plain = decrypt_bytes(blob, key)
        return plain, True               # plain 可能是 None（密钥不对）
    return blob, False


# ---------------------------------------------------------------------------
# ② 卡密服务器下发密钥
# ---------------------------------------------------------------------------
def license_key_from_payload(biz):
    """从卡密验证返回的 `ok|...` 里取模型密钥。

    约定的字段（服务端在 ok 后面追加一段即可，不影响老解析）：
        ok|...|<其它字段>|mk=<hex 或 base64>
    例： ok|permanent|1|43200|mk=831eae8a960af0166dab9e740ed3fe31...
    取不到返回 None（此时客户端回退到内置密钥，老服务器照常能用）。
    """
    try:
        s = str(biz or "")
        for part in s.split("|"):
            p = part.strip()
            if p.startswith("mk=") and len(p) > 3:
                return p[3:].strip()
    except Exception:
        pass
    return None


if __name__ == "__main__":                # 自测：加解密往返 + 篡改检测
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    demo = b"hello onnx model " * 1000
    blob = encrypt_bytes(demo)
    back = decrypt_bytes(blob)
    print("往返一致:", back == demo, " 密文长度:", len(blob))
    bad = bytearray(blob)
    bad[-1] ^= 0x01
    print("篡改后被拒:", decrypt_bytes(bytes(bad)) is None)
    print("错密钥被拒:", decrypt_bytes(blob, b"wrong-key") is None)
