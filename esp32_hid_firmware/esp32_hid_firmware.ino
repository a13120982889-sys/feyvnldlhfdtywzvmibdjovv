#include <Arduino.h>
#include <USB.h>
#include <USBHID.h>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <tusb.h>

namespace {
constexpr uint8_t keyboardReportId = 1;
constexpr uint8_t relativeMouseReportId = 2;
constexpr uint8_t absoluteMouseReportId = 3;
constexpr size_t maxLineLength = 127;
constexpr uint32_t controllerTimeoutMs = 6000;
constexpr uint8_t maxJumpRounds = 10;

constexpr uint8_t reportDescriptor[] = {
    TUD_HID_REPORT_DESC_KEYBOARD(HID_REPORT_ID(keyboardReportId)),
    TUD_HID_REPORT_DESC_MOUSE(HID_REPORT_ID(relativeMouseReportId)),
    TUD_HID_REPORT_DESC_ABSMOUSE(HID_REPORT_ID(absoluteMouseReportId)),
};

class CompositeHid : public USBHIDDevice {
 public:
  CompositeHid() { hid.addDevice(this, sizeof(reportDescriptor)); }

  void begin() { hid.begin(); }

  uint16_t _onGetDescriptor(uint8_t *buffer) override {
    memcpy(buffer, reportDescriptor, sizeof(reportDescriptor));
    return sizeof(reportDescriptor);
  }

  bool sendKeyboard(const hid_keyboard_report_t &report) {
    return hid.SendReport(keyboardReportId, &report, sizeof(report));
  }

  bool sendRelative(const hid_mouse_report_t &report) {
    return hid.SendReport(relativeMouseReportId, &report, sizeof(report));
  }

  bool sendAbsolute(int16_t x, int16_t y) {
    // Button state belongs to the relative collection, including while a drag
    // uses absolute positioning. Keep this second collection position-only.
    hid_abs_mouse_report_t report{};
    report.x = x;
    report.y = y;
    return hid.SendReport(absoluteMouseReportId, &report, sizeof(report));
  }

 private:
  USBHID hid;
};

CompositeHid device;
hid_keyboard_report_t keyboardState{};
struct JumpRound {
  uint16_t delay;
  uint16_t gapAfter;
};

struct JumpPlan {
  uint8_t jump;
  uint8_t attack;
  uint16_t hold;
  uint16_t extra;
  uint8_t count;
  JumpRound rounds[maxJumpRounds];
};

enum class JumpStage : uint8_t { Idle, Jump, Attack, Extra, Finish };

struct JumpExecution {
  JumpPlan plan;
  JumpStage stage;
  uint8_t round;
  bool jumpDown;
  bool attackDown;
  uint32_t nextAt;
  uint32_t jumpUpAt;
  uint32_t attackUpAt;
};

JumpExecution jumping{};
uint8_t heldButtons = 0;
std::atomic<uint32_t> usbChangeCount{0};
uint32_t observedUsbChanges = 0;
bool previousReady = false;
bool neutralRequired = true;
uint32_t lastNeutralAttempt = 0;
uint32_t lastCommandReceived = 0;
bool controllerActive = false;

char line[maxLineLength + 1];
size_t lineLength = 0;
bool invalidLine = false;

void usbChanged(void *, esp_event_base_t, int32_t, void *) {
  usbChangeCount.fetch_add(1, std::memory_order_relaxed);
}

bool usbReady() {
  return tud_mounted() && !tud_suspended();
}

bool refreshUsbState() {
  const bool ready = usbReady();
  const uint32_t changes = usbChangeCount.load(std::memory_order_relaxed);
  if (changes != observedUsbChanges || ready != previousReady) {
    observedUsbChanges = changes;
    previousReady = ready;
    neutralRequired = true;
    keyboardState = {};
    jumping = {};
    heldButtons = 0;
  }
  return ready;
}

bool sendNeutralReports() {
  const hid_keyboard_report_t keyboard{};
  const hid_mouse_report_t mouse{};
  return device.sendKeyboard(keyboard) && device.sendRelative(mouse);
}

void syncNeutralReports() {
  const uint32_t now = millis();
  if (refreshUsbState() && neutralRequired && now - lastNeutralAttempt >= 20) {
    lastNeutralAttempt = now;
    neutralRequired = !sendNeutralReports();
  }
}

void clearInputState() {
  keyboardState = {};
  jumping = {};
  heldButtons = 0;
  neutralRequired = true;
}

void markControllerActive() {
  lastCommandReceived = millis();
  controllerActive = true;
}

void replyError(const char *reason) {
  Serial0.print("ERR ");
  Serial0.println(reason);
}

void replyReport(bool delivered) {
  if (delivered) {
    Serial0.println("OK");
  } else {
    clearInputState();
    replyError(usbReady() ? "HID_SEND_FAILED" : "USB_NOT_READY");
  }
}

bool parseNumber(const char *token, long lower, long upper, long &value) {
  if (token == nullptr) {
    return false;
  }
  char *end = nullptr;
  errno = 0;
  const long number = strtol(token, &end, 10);
  if (end == token || *end != '\0' || errno == ERANGE || number < lower || number > upper) {
    return false;
  }
  value = number;
  return true;
}

bool changeKey(hid_keyboard_report_t &report, uint8_t usage, bool down) {
  if (usage >= 0xe0) {
    const uint8_t bit = uint8_t(1U << (usage - 0xe0));
    if (down) {
      report.modifier |= bit;
    } else {
      report.modifier &= ~bit;
    }
  } else {
    uint8_t *empty = nullptr;
    uint8_t *existing = nullptr;
    for (uint8_t &key : report.keycode) {
      if (key == usage) {
        existing = &key;
        break;
      }
      if (key == 0 && empty == nullptr) {
        empty = &key;
      }
    }
    if (down && existing == nullptr) {
      if (empty == nullptr) {
        return false;
      }
      *empty = usage;
    } else if (!down && existing != nullptr) {
      *existing = 0;
    }
  }
  return true;
}

bool keyHeld(const hid_keyboard_report_t &report, uint8_t usage) {
  if (usage >= 0xe0) {
    return (report.modifier & (1U << (usage - 0xe0))) != 0;
  }
  for (const uint8_t key : report.keycode) {
    if (key == usage) {
      return true;
    }
  }
  return false;
}

bool addJumpKeys(hid_keyboard_report_t &report) {
  return (!jumping.jumpDown || changeKey(report, jumping.plan.jump, true)) &&
         (!jumping.attackDown || changeKey(report, jumping.plan.attack, true));
}

void sendKey(uint8_t usage, bool down) {
  hid_keyboard_report_t base = keyboardState;
  if (!changeKey(base, usage, down)) {
    replyError("KEY_ROLLOVER");
    return;
  }
  hid_keyboard_report_t report = base;
  if (!addJumpKeys(report)) {
    replyError("KEY_ROLLOVER");
    return;
  }
  const bool delivered = device.sendKeyboard(report);
  if (delivered) {
    keyboardState = base;
  }
  replyReport(delivered);
}

bool cancelJumpAttack() {
  const bool pressed = jumping.jumpDown || jumping.attackDown;
  jumping = {};
  return !pressed || (refreshUsbState() && device.sendKeyboard(keyboardState));
}

bool sendJumpKeys() {
  hid_keyboard_report_t report = keyboardState;
  if (!addJumpKeys(report)) {
    if (!cancelJumpAttack()) {
      clearInputState();
    }
    return false;
  }
  if (!device.sendKeyboard(report)) {
    clearInputState();
    return false;
  }
  return true;
}

bool timeReached(uint32_t now, uint32_t target) {
  return int32_t(now - target) >= 0;
}

void advanceJumpAttack() {
  if (jumping.stage == JumpStage::Idle) {
    return;
  }
  uint32_t now = millis();
  const bool releaseJump = jumping.jumpDown && timeReached(now, jumping.jumpUpAt);
  const bool releaseAttack = jumping.attackDown && timeReached(now, jumping.attackUpAt);
  if (releaseJump || releaseAttack) {
    jumping.jumpDown = jumping.jumpDown && !releaseJump;
    jumping.attackDown = jumping.attackDown && !releaseAttack;
    if (!sendJumpKeys()) {
      return;
    }
    now = millis();
    if (releaseAttack && jumping.stage == JumpStage::Extra) {
      jumping.nextAt = now + jumping.plan.extra;
    }
  }
  if (!timeReached(now, jumping.nextAt)) {
    return;
  }
  switch (jumping.stage) {
    case JumpStage::Jump:
      if (keyHeld(keyboardState, jumping.plan.jump)) {
        if (!cancelJumpAttack()) {
          clearInputState();
        }
        return;
      }
      jumping.jumpDown = true;
      if (sendJumpKeys()) {
        now = millis();
        jumping.jumpUpAt = now + jumping.plan.hold;
        jumping.nextAt = now + jumping.plan.rounds[jumping.round].delay;
        jumping.stage = JumpStage::Attack;
      }
      break;
    case JumpStage::Attack:
    case JumpStage::Extra: {
      if (jumping.attackDown) {
        break;
      }
      if (keyHeld(keyboardState, jumping.plan.attack)) {
        if (!cancelJumpAttack()) {
          clearInputState();
        }
        return;
      }
      const bool extraPending = jumping.stage == JumpStage::Attack && jumping.plan.extra != 0;
      jumping.attackDown = true;
      if (sendJumpKeys()) {
        jumping.attackUpAt = millis() + jumping.plan.hold;
        jumping.stage = extraPending ? JumpStage::Extra : JumpStage::Finish;
      }
      break;
    }
    case JumpStage::Finish:
      if (jumping.attackDown || jumping.jumpDown) {
        break;
      }
      ++jumping.round;
      if (jumping.round >= jumping.plan.count) {
        jumping = {};
      } else {
        jumping.nextAt = now + jumping.plan.rounds[jumping.round - 1].gapAfter;
        jumping.stage = JumpStage::Jump;
      }
      break;
    case JumpStage::Idle:
      break;
  }
}

void acceptJumpAttack(char *context) {
  const auto next = [&context]() { return strtok_r(nullptr, " \t", &context); };
  long jump, attack, hold, extra, value;
  JumpPlan plan{};
  if (!parseNumber(next(), 4, 231, jump) || !parseNumber(next(), 4, 231, attack) || jump == attack ||
      !parseNumber(next(), 20, 200, hold) || !parseNumber(next(), 0, 150, extra) ||
      (extra != 0 && extra < 20) || !parseNumber(next(), 0, 5000, value)) {
    replyError("ARGS");
    return;
  }
  plan.jump = uint8_t(jump);
  plan.attack = uint8_t(attack);
  plan.hold = uint16_t(hold);
  plan.extra = uint16_t(extra);
  plan.count = 1;
  plan.rounds[0].delay = uint16_t(value);
  while (const char *gap = next()) {
    if (plan.count == maxJumpRounds || !parseNumber(gap, 0, 5000, value)) {
      replyError("ARGS");
      return;
    }
    plan.rounds[plan.count - 1].gapAfter = uint16_t(value);
    if (!parseNumber(next(), 0, 5000, value)) {
      replyError("ARGS");
      return;
    }
    plan.rounds[plan.count++].delay = uint16_t(value);
  }
  markControllerActive();
  if (!refreshUsbState() || neutralRequired) {
    replyError("USB_NOT_READY");
    return;
  }
  if (jumping.stage != JumpStage::Idle || keyHeld(keyboardState, plan.jump) || keyHeld(keyboardState, plan.attack)) {
    replyError("BUSY");
    return;
  }
  jumping = {};
  jumping.plan = plan;
  jumping.stage = JumpStage::Jump;
  jumping.nextAt = millis();
  Serial0.println("OK");
}

void sendMouse(int8_t x, int8_t y, int8_t wheel, uint8_t buttons) {
  hid_mouse_report_t report{};
  report.buttons = buttons;
  report.x = x;
  report.y = y;
  report.wheel = wheel;
  const bool delivered = device.sendRelative(report);
  if (delivered) {
    heldButtons = buttons;
  }
  replyReport(delivered);
}

void handleLine() {
  char *context = nullptr;
  const char *command = strtok_r(line, " \t", &context);
  if (command == nullptr) {
    return;
  }
  if (strcmp(command, "JA") == 0) {
    acceptJumpAttack(context);
    return;
  }
  const char *first = strtok_r(nullptr, " \t", &context);
  const char *second = strtok_r(nullptr, " \t", &context);
  if (strtok_r(nullptr, " \t", &context) != nullptr) {
    replyError("ARGS");
    return;
  }

  if (strcmp(command, "PING") == 0 || strcmp(command, "RA") == 0 || strcmp(command, "JC") == 0) {
    if (first != nullptr) {
      replyError("ARGS");
      return;
    }
    markControllerActive();
    const bool ready = refreshUsbState();
    if (strcmp(command, "PING") == 0) {
      Serial0.println(ready ? "PONG ESP32S3 HID 2 1" : "PONG ESP32S3 HID 2 0");
      return;
    }
    if (strcmp(command, "JC") == 0) {
      replyReport(cancelJumpAttack());
      return;
    }
    clearInputState();
    if (ready) {
      lastNeutralAttempt = millis();
      neutralRequired = !sendNeutralReports();
    }
    Serial0.println("OK");
    return;
  }

  const bool keyDown = strcmp(command, "KD") == 0;
  const bool keyUp = strcmp(command, "KU") == 0;
  const bool buttonDown = strcmp(command, "MD") == 0;
  const bool buttonUp = strcmp(command, "MU") == 0;
  const bool relative = strcmp(command, "MM") == 0;
  const bool absolute = strcmp(command, "MA") == 0;
  const bool wheel = strcmp(command, "MW") == 0;

  long x = 0;
  long y = 0;
  bool validArguments = false;
  if (keyDown || keyUp) {
    validArguments = second == nullptr && parseNumber(first, 4, 231, x);
  } else if (buttonDown || buttonUp) {
    validArguments = second == nullptr && parseNumber(first, 1, 4, x) && (x == 1 || x == 2 || x == 4);
  } else if (relative) {
    validArguments = parseNumber(first, -127, 127, x) && parseNumber(second, -127, 127, y);
  } else if (absolute) {
    validArguments = parseNumber(first, 0, 32767, x) && parseNumber(second, 0, 32767, y);
  } else if (wheel) {
    validArguments = second == nullptr && parseNumber(first, -127, 127, x);
  } else {
    replyError("UNKNOWN_COMMAND");
    return;
  }
  if (!validArguments) {
    replyError("ARGS");
    return;
  }
  markControllerActive();
  if (!refreshUsbState() || neutralRequired) {
    replyError("USB_NOT_READY");
    return;
  }

  if (keyDown || keyUp) {
    sendKey(uint8_t(x), keyDown);
  } else if (buttonDown || buttonUp) {
    const uint8_t buttons = buttonDown ? heldButtons | uint8_t(x) : heldButtons & ~uint8_t(x);
    sendMouse(0, 0, 0, buttons);
  } else if (relative) {
    sendMouse(int8_t(x), int8_t(y), 0, heldButtons);
  } else if (absolute) {
    replyReport(device.sendAbsolute(int16_t(x), int16_t(y)));
  } else {
    sendMouse(0, 0, int8_t(x), heldButtons);
  }
}

void acceptByte(uint8_t byte) {
  if (byte == '\n') {
    if (invalidLine) {
      replyError("LINE");
    } else {
      if (lineLength > 0 && line[lineLength - 1] == '\r') {
        --lineLength;
      }
      line[lineLength] = '\0';
      handleLine();
    }
    lineLength = 0;
    invalidLine = false;
    return;
  }
  const bool printable = byte == '\t' || byte == '\r' || (byte >= 32 && byte <= 126);
  const bool strayCR = lineLength > 0 && line[lineLength - 1] == '\r';
  if (!printable || strayCR || lineLength == maxLineLength) {
    invalidLine = true;
  } else if (!invalidLine) {
    line[lineLength++] = char(byte);
  }
}
}  // namespace

void setup() {
  Serial0.begin(115200);
  device.begin();
  USB.onEvent(usbChanged);
  USB.begin();
}

void loop() {
  if (controllerActive && millis() - lastCommandReceived >= controllerTimeoutMs) {
    controllerActive = false;
    clearInputState();
  }
  syncNeutralReports();
  for (uint8_t byteCount = 0; byteCount < 96 && Serial0.available() > 0; ++byteCount) {
    acceptByte(uint8_t(Serial0.read()));
  }
  advanceJumpAttack();
  delay(1);
}

