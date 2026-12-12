using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("JuVon-Maple-Auto")]
[assembly: AssemblyProduct("JuVon-Maple-Auto")]
[assembly: AssemblyDescription("JuVon-Maple-Auto")]
[assembly: AssemblyVersion("3.9.1.0")]
[assembly: AssemblyFileVersion("3.9.1.0")]

internal static class Launcher
{
    const string AppName = "JuVon-Maple-Auto";
    static readonly Queue<string> Recent = new Queue<string>();

    static void Receive(object sender, DataReceivedEventArgs e)
    {
        string line = e.Data;
        if (String.IsNullOrWhiteSpace(line)) return;
        lock (Recent)
        {
            while (Recent.Count >= 12) Recent.Dequeue();
            Recent.Enqueue(line.Length > 380 ? line.Substring(0, 380) : line);
        }
    }

    static int Error(string text, int status)
    {
        MessageBox.Show(text, AppName, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return status;
    }

    [STAThread]
    static int Main()
    {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(dir, ".venv", "Scripts", "python.exe");
        string script = Path.Combine(dir, "ceshi_latest.py");
        if (!File.Exists(python)) return Error("找不到项目的 Python 环境\n" + python, 1);
        if (!File.Exists(script)) return Error("找不到项目脚本\n" + script, 1);
        try
        {
            var start = new ProcessStartInfo
            {
                FileName = python, Arguments = "-u \"" + script + "\"",
                WorkingDirectory = dir, UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
            };
            start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            using (var p = new Process { StartInfo = start })
            {
                p.OutputDataReceived += Receive;
                p.ErrorDataReceived += Receive;
                if (!p.Start()) return Error("无法启动项目的 Python 进程。", 1);
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                p.WaitForExit();
                if (p.ExitCode == 0) return 0;
                return Error("项目进程退出，错误代码 " + p.ExitCode + "\n\n" +
                             String.Join(Environment.NewLine, Recent.ToArray()), p.ExitCode);
            }
        }
        catch (Exception ex) { return Error("启动失败\n" + ex.Message, 1); }
    }
}
