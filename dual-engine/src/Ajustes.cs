using System.Text.Json;

namespace MotorDual;

/// <summary>motor-dual.json, next to the exe: where the two engines are. To update one of them, change its folder here.</summary>
public sealed class Ajustes
{
    /// <summary>Folder of the original llama-server (used with --engine llama, for --help and as the helper).</summary>
    public string LlamaDir { get; set; } = "";
    /// <summary>The "control" folder of Strata (the one with serve\server.py and python\python.exe).</summary>
    public string StrataControl { get; set; } = "";
    /// <summary>Folder of the Strata engine (strata.exe and strata-vision.exe).</summary>
    public string StrataEngine { get; set; } = "";
    /// <summary>Where the models prepared for Strata are kept, in order of preference.</summary>
    public string[] Cache { get; set; } = [];
    /// <summary>Strata options that win over the computed ones, e.g. ["--spec","4"].</summary>
    public string[] StrataArgs { get; set; } = [];
    /// <summary>Environment variables for Strata.</summary>
    public Dictionary<string, string> StrataEnv { get; set; } = [];
    /// <summary>Use llama.cpp when Strata cannot run the model or does not start.</summary>
    public bool FallbackToLlama { get; set; } = true;

    /// <summary>Language of the messages: "en" or "es".</summary>
    public string Language { get; set; } = "en";

    public string LlamaExe => Path.Combine(LlamaDir, "llama-server.exe");
    public string Python => Path.Combine(StrataControl, "python", "python.exe");
    public string StrataExe => Path.Combine(StrataEngine, "strata.exe");
    public string VisionExe => Path.Combine(StrataEngine, "strata-vision.exe");

    public static Ajustes Leer()
    {
        var f = Path.Combine(AppContext.BaseDirectory, "motor-dual.json");
        if (!File.Exists(f)) return new();
        return JsonSerializer.Deserialize<Ajustes>(File.ReadAllText(f), new JsonSerializerOptions
        { PropertyNameCaseInsensitive = true, ReadCommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true }) ?? new();
    }
}

public static class Reg
{
    private static readonly object L = new();
    public static bool Es;
    public static string T(string es, string en) => Es ? es : en;
    /// <summary>A line of the dual engine itself. Front-ends read "[motor] activo=strata|llama"; that key is the same in every language.</summary>
    public static void Motor(string s) => Linea("[motor] " + s);
    public static void Error(string s) { lock (L) { Console.Error.WriteLine(s); Console.Error.Flush(); } }
    public static void Linea(string s) { lock (L) { Console.Out.WriteLine(s); Console.Out.Flush(); } }
}
