using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Twitch Clipper AI")]
[assembly: AssemblyProduct("Twitch Clipper AI")]
[assembly: AssemblyDescription("Авто-нарезчик стримов Twitch в YouTube Shorts и TikTok 9:16")]
[assembly: AssemblyVersion("2.0.0.0")]
[assembly: AssemblyFileVersion("2.0.0.0")]

namespace TwitchClipperLauncher
{
    internal static class Program
    {
        private static string QuoteArg(string arg)
        {
            if (arg == null)
            {
                return "\"\"";
            }
            if (arg.Length > 0 && arg.IndexOfAny(new[] { ' ', '\t', '\n', '\v', '"' }) == -1)
            {
                return arg;
            }
            var sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char ch in arg)
            {
                if (ch == '\\')
                {
                    backslashes++;
                }
                else if (ch == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(ch);
                }
            }
            if (backslashes > 0)
            {
                sb.Append('\\', backslashes * 2);
            }
            sb.Append('"');
            return sb.ToString();
        }

        [STAThread]
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string guiPath = Path.Combine(baseDir, "gui.py");
            if (!File.Exists(guiPath))
            {
                MessageBox.Show(
                    "Не найден файл gui.py рядом с TwitchClipperAI.exe:\n" + guiPath,
                    "Twitch Clipper AI",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            string pywPath = Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe");
            if (!File.Exists(pywPath))
            {
                pywPath = Path.Combine(baseDir, ".venv", "Scripts", "python.exe");
            }
            if (!File.Exists(pywPath))
            {
                MessageBox.Show(
                    "Не найдено виртуальное окружение .venv рядом с TwitchClipperAI.exe.\n" +
                    "Ожидался путь:\n" + Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe"),
                    "Twitch Clipper AI",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            var argBuilder = new StringBuilder();
            argBuilder.Append(QuoteArg(guiPath));
            if (args != null)
            {
                foreach (string a in args)
                {
                    argBuilder.Append(' ');
                    argBuilder.Append(QuoteArg(a));
                }
            }

            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = pywPath,
                    Arguments = argBuilder.ToString(),
                    WorkingDirectory = baseDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";

                using (Process proc = Process.Start(psi))
                {
                    if (proc == null)
                    {
                        MessageBox.Show(
                            "Не удалось запустить процесс приложения.",
                            "Twitch Clipper AI",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error
                        );
                        return 1;
                    }

                    if (proc.WaitForExit(800))
                    {
                        int exitCode = proc.ExitCode;
                        if (exitCode != 0)
                        {
                            MessageBox.Show(
                                "Приложение завершилось с ошибкой при запуске.\nКод выхода: " + exitCode,
                                "Twitch Clipper AI",
                                MessageBoxButtons.OK,
                                MessageBoxIcon.Error
                            );
                        }
                        return exitCode;
                    }
                }
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Ошибка при запуске Twitch Clipper AI:\n" + ex.Message,
                    "Twitch Clipper AI",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }
    }
}
