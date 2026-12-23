using System.Text.RegularExpressions;

namespace MotorDual;

/// <summary>Reads the llama-server command line. Which options exist and take a value comes from the --help of the installed llama-server.</summary>
public sealed class Argumentos
{
    public List<(string Opcion, string? Valor)> Lista { get; } = [];
    /// <summary>The command line as it came (for options with two values, such as --control-vector-layer-range).</summary>
    public List<string> Crudos { get; } = [];
    private readonly Dictionary<string, string> _canon = new(StringComparer.Ordinal);

    // the options with a value that matter here, in case --help cannot be read
    private static readonly string[][] Conocidas =
    [
        ["-m", "--model"], ["-mm", "--mmproj"], ["--port"], ["--host"], ["-c", "--ctx-size"], ["-np", "--parallel"], ["--api-key"], ["--api-key-file"],
        ["-a", "--alias"], ["--temp", "--temperature"], ["--top-k"], ["--top-p"], ["--min-p"], ["--repeat-penalty"], ["--presence-penalty"],
        ["--frequency-penalty"], ["-n", "--predict", "--n-predict"], ["--reasoning-budget"], ["--chat-template-kwargs"], ["-ctk", "--cache-type-k"],
        ["-md", "--model-draft", "--spec-draft-model"], ["--mmproj-device"], ["--image-max-tokens"], ["-t", "--threads"], ["--api-prefix"], ["-s", "--seed"],
        ["-ngl", "--gpu-layers", "--n-gpu-layers"], ["-ot", "--override-tensor"], ["-dev", "--device"], ["-ts", "--tensor-split"], ["--moe-cache-mib"], ["--spec-type"],
        ["-ctv", "--cache-type-v"], ["-cram", "--cache-ram"], ["-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"], ["-fitt", "--fit-target"],
        ["-b", "--batch-size"], ["--spec-draft-p-min", "--draft-p-min"],
        ["--kv-unified-per-slot"], ["--rope-scaling"], ["--rope-scale"], ["--rope-freq-base"], ["--rope-freq-scale"], ["--yarn-orig-ctx"],
        ["--yarn-ext-factor"], ["--yarn-attn-factor"], ["--yarn-beta-fast"], ["--yarn-beta-slow"], ["--control-vector"], ["--control-vector-scaled"],
    ];

    public Argumentos(IReadOnlyList<string> args, OpcionesLlama ops)
    {
        foreach (var g in Conocidas) foreach (var o in g) _canon[o] = g[^1].StartsWith("--spec-draft") ? "--model-draft" : g.Length > 1 ? g[1] : g[0];
        Crudos.AddRange(args);
        for (int i = 0; i < args.Count; i++)
        {
            var a = args[i];
            if (!EsOpcion(a)) continue;                                   // stray value: skipped
            string? v = null;
            bool lleva = ops.LlevaValor(a) ?? (_canon.ContainsKey(a) || (i + 1 < args.Count && !EsOpcion(args[i + 1])));
            if (lleva && i + 1 < args.Count) v = args[++i];
            Lista.Add((a, v));
        }
    }

    public static bool EsOpcion(string s) => s.Length > 1 && s[0] == '-' && !Regex.IsMatch(s, @"^-\d");

    public string? Valor(string canon)
    {
        for (int i = Lista.Count - 1; i >= 0; i--)
            if ((_canon.TryGetValue(Lista[i].Opcion, out var c) ? c : Lista[i].Opcion) == canon) return Lista[i].Valor;
        return null;
    }
    public long Entero(string canon, long def) => long.TryParse(Valor(canon), out var v) ? v : def;
    public double? Numero(string canon) => double.TryParse(Valor(canon), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : null;
}

/// <summary>The options of the installed llama-server and whether they take a value (read from its --help).</summary>
public sealed class OpcionesLlama
{
    private readonly Dictionary<string, bool> _ops = new(StringComparer.Ordinal);
    public bool Leidas => _ops.Count > 0;
    public bool? LlevaValor(string o) => _ops.TryGetValue(o, out var v) ? v : null;
    public bool Admite(string o) => _ops.ContainsKey(o);

    public static OpcionesLlama Leer(string exe)
    {
        var r = new OpcionesLlama();
        try
        {
            var (cod, txt) = Procesos.Ejecutar(exe, ["--help"], 20000);
            foreach (var l in txt.Split('\n'))
            {
                // "-c,    --ctx-size N                     texto"   /  "--jinja, --no-jinja    texto"
                if (l.Length == 0 || l[0] != '-') continue;
                var cab = Regex.Split(l.TrimEnd(), @"\s{4,}(?=[^\s-])")[0];
                var ops = Regex.Matches(cab, @"(?<![\w-])(-{1,2}[A-Za-z][\w-]*)").Select(m => m.Value).ToList();
                if (ops.Count == 0) continue;
                var tras = cab[(cab.LastIndexOf(ops[^1], StringComparison.Ordinal) + ops[^1].Length)..].Trim(' ', ',');
                foreach (var o in ops) r._ops[o] = tras.Length > 0;
            }
        }
        catch { }
        return r;
    }
}
