using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace MotorDual;

/// <summary>The public port. Chat goes to Strata; what only llama-server has (/tokenize, /apply-template, /tools, the web UI...)
/// is answered by an idle, original llama-server without GPU. /health, /metrics and /slots use the llama.cpp format.</summary>
public sealed class Pasarela(Argumentos arg, Strata st, string? clave)
{
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    private readonly HttpClient _http = new(new SocketsHttpHandler { UseProxy = false, AllowAutoRedirect = false, AutomaticDecompression = DecompressionMethods.None, PooledConnectionLifetime = TimeSpan.FromMinutes(10) }) { Timeout = Timeout.InfiniteTimeSpan };
    public volatile bool Lista;
    public volatile bool AuxListo;
    public int PuertoAux;
    public string ClaveAux = "";
    private WebApplication? _app;
    private long _tarea;

    // counters of /metrics (they grow when an answer ends, as in llama.cpp)
    private readonly object _l = new();
    private double _pTok, _pSeg, _gTok, _gSeg, _ultP, _ultG;
    private int _enCurso;
    private readonly ConcurrentDictionary<long, bool> _vivas = new();

    private static readonly HashSet<string> Chat = new(StringComparer.OrdinalIgnoreCase)
    { "/v1/chat/completions", "/chat/completions", "/api/chat", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/responses" };
    private static readonly HashSet<string> Crudo = new(StringComparer.OrdinalIgnoreCase) { "/completion", "/completions", "/v1/completions" };

    public async Task Abrir(string host, int puerto)
    {
        var b = WebApplication.CreateSlimBuilder();
        b.Logging.ClearProviders();
        b.WebHost.ConfigureKestrel(k =>
        {
            k.Limits.MaxRequestBodySize = null; k.Limits.MinRequestBodyDataRate = null; k.Limits.MinResponseDataRate = null; k.AddServerHeader = false;
            if (IPAddress.TryParse(host, out var ip)) k.Listen(ip, puerto); else k.ListenLocalhost(puerto);
        });
        _app = b.Build();
        _app.Run(Atender);
        await _app.StartAsync();
    }
    public async Task Cerrar() { if (_app != null) { using var c = new CancellationTokenSource(2000); try { await _app.StopAsync(c.Token); } catch { } await _app.DisposeAsync(); _app = null; } }

    // ------------------------------------------------------------ routing
    private async Task Atender(HttpContext c)
    {
        try
        {
            Cors(c);
            if (c.Request.Method == "OPTIONS") { c.Response.StatusCode = 204; return; }
            var p = c.Request.Path.Value ?? "/";
            var pre = arg.Valor("--api-prefix")?.TrimEnd('/');
            if (!string.IsNullOrEmpty(pre) && p.StartsWith(pre, StringComparison.Ordinal)) p = p[pre.Length..];
            if (p.Length > 1) p = p.TrimEnd('/');
            if (p is "/health" or "/v1/health")
            {
                if (Lista) await Json(c, 200, "{\"status\":\"ok\"}"); else await Cargando(c);
                return;
            }
            bool web = c.Request.Method == "GET" && (p == "/" || Regex.IsMatch(p, @"\.(html|js|css|svg|png|ico|webmanifest|json|woff2?)$") || p is "/v1/models" or "/models");
            if (!web && !Permitida(c)) { await Json(c, 401, "{\"error\":{\"code\":401,\"message\":\"Invalid API Key\",\"type\":\"authentication_error\"}}"); return; }
            if (!Lista) { await Cargando(c); return; }
            if (p == "/metrics") { await Metricas(c); return; }
            if (p == "/slots" && c.Request.Method == "GET") { await Slots(c); return; }
            if (p == "/props" && c.Request.Method == "GET") { await Props(c); return; }
            if (c.Request.Method == "POST" && Chat.Contains(p)) { await HaciaStrata(c, p); return; }
            if (c.Request.Method == "POST" && Crudo.Contains(p)) { await Completar(c, p.StartsWith("/v1")); return; }
            if (p is "/v1/models" or "/models") { await Pasar(c, st.Puerto, "/v1/models", st.Clave, null); return; }
            if (!AuxListo) { await Json(c, 501, "{\"error\":{\"code\":501,\"message\":\"not available with strata (the llama.cpp helper is not running)\",\"type\":\"not_supported_error\"}}"); return; }
            await Pasar(c, PuertoAux, p, ClaveAux, null);
        }
        catch (OperationCanceledException) { }
        catch (Exception e)
        {
            if (!c.Response.HasStarted) await Json(c, 502, new JsonObject { ["error"] = new JsonObject { ["code"] = 502, ["message"] = "dual engine: " + e.Message, ["type"] = "server_error" } }.ToJsonString());
            else c.Abort();
        }
    }

    private static void Cors(HttpContext c)
    {
        var o = c.Request.Headers.Origin.ToString(); if (o.Length == 0) return;
        var h = c.Response.Headers;
        h["Access-Control-Allow-Origin"] = o; h["Vary"] = "Origin";
        if (c.Request.Method == "OPTIONS") { h["Access-Control-Allow-Methods"] = "GET, POST, DELETE"; h["Access-Control-Allow-Headers"] = "*, Authorization, Content-Type"; h["Access-Control-Allow-Credentials"] = "true"; }
    }

    private bool Permitida(HttpContext c)
    {
        if (string.IsNullOrEmpty(clave)) return true;
        var a = c.Request.Headers.Authorization.ToString();
        var k = a.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ? a[7..].Trim() : c.Request.Headers["X-Api-Key"].ToString();
        var x = Encoding.UTF8.GetBytes(k);
        return clave.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Any(v => CryptographicOperations.FixedTimeEquals(x, Encoding.UTF8.GetBytes(v)));
    }

    private static Task Cargando(HttpContext c) => Json(c, 503, "{\"error\":{\"message\":\"Loading model\",\"type\":\"unavailable_error\",\"code\":503}}");
    private static async Task Json(HttpContext c, int cod, string s) { c.Response.StatusCode = cod; c.Response.ContentType = "application/json; charset=utf-8"; await c.Response.WriteAsync(s); }

    // ------------------------------------------------------------ forward as is
    private async Task<HttpResponseMessage> Enviar(HttpContext c, int puerto, string ruta, string? k, byte[]? cuerpo)
    {
        var m = new HttpRequestMessage(new HttpMethod(c.Request.Method), $"http://127.0.0.1:{puerto}{ruta}{c.Request.QueryString}");
        if (cuerpo != null) m.Content = new ByteArrayContent(cuerpo);
        else if (c.Request.ContentLength > 0 || c.Request.Headers.TransferEncoding.Count > 0) m.Content = new StreamContent(c.Request.Body);
        foreach (var h in c.Request.Headers)
        {
            // Origin/Referer/Host/key are handled here: the inner servers only talk to the dual engine
            if (h.Key.ToLowerInvariant() is "host" or "origin" or "referer" or "authorization" or "x-api-key" or "content-length" or "transfer-encoding" or "connection" or "accept-encoding" or "expect") continue;
            if (h.Key.StartsWith("sec-", StringComparison.OrdinalIgnoreCase)) continue;
            if (!m.Headers.TryAddWithoutValidation(h.Key, h.Value.ToArray())) m.Content?.Headers.TryAddWithoutValidation(h.Key, h.Value.ToArray());
        }
        if (!string.IsNullOrEmpty(k)) m.Headers.TryAddWithoutValidation("Authorization", "Bearer " + k);
        if (puerto == PuertoAux && c.Request.Headers.AcceptEncoding.ToString() is { Length: > 0 } ae) m.Headers.TryAddWithoutValidation("Accept-Encoding", ae);        // the web UI of llama.cpp is served compressed
        return await _http.SendAsync(m, HttpCompletionOption.ResponseHeadersRead, c.RequestAborted);
    }

    private static void Cabeceras(HttpContext c, HttpResponseMessage r)
    {
        c.Response.StatusCode = (int)r.StatusCode;
        foreach (var h in r.Headers.Concat(r.Content.Headers))
            if (h.Key.ToLowerInvariant() is not ("transfer-encoding" or "connection" or "content-length" or "server" or "keep-alive" or "date" or "vary") && !h.Key.StartsWith("access-control", StringComparison.OrdinalIgnoreCase))
                c.Response.Headers[h.Key] = h.Value.ToArray();
    }

    private async Task Pasar(HttpContext c, int puerto, string ruta, string? k, byte[]? cuerpo)
    {
        using var r = await Enviar(c, puerto, ruta, k, cuerpo);
        Cabeceras(c, r);
        await using var s = await r.Content.ReadAsStreamAsync(c.RequestAborted);
        var buf = new byte[32768]; int n;
        while ((n = await s.ReadAsync(buf, c.RequestAborted)) > 0) { await c.Response.Body.WriteAsync(buf.AsMemory(0, n), c.RequestAborted); await c.Response.Body.FlushAsync(c.RequestAborted); }
    }

    // ------------------------------------------------------------ chat -> Strata
    /// <summary>The sampling values of the command line are the defaults of the requests that do not set them.</summary>
    private void PorDefecto(JsonObject j)
    {
        void P(string k, string op, bool entero = false)
        {
            if (j.ContainsKey(k) && j[k] != null) return;
            if (arg.Numero(op) is not { } v) return;
            j[k] = entero ? JsonValue.Create((long)v) : JsonValue.Create(v);
        }
        P("temperature", "--temperature"); P("top_p", "--top-p"); P("top_k", "--top-k", true); P("min_p", "--min-p");
        P("repeat_penalty", "--repeat-penalty"); P("presence_penalty", "--presence-penalty"); P("frequency_penalty", "--frequency-penalty");
        // the GPU sampler of Strata takes top_k from 1 to 64 (0 and -1 in llama.cpp = no limit)
        if (j["top_k"] is JsonValue tk && tk.TryGetValue<double>(out var t) && (t > 64 || t < 1)) j["top_k"] = 64;
        if (j["repeat_penalty"] is { } rp && !j.ContainsKey("repetition_penalty")) j["repetition_penalty"] = rp.DeepClone();
        if (!j.ContainsKey("max_tokens") && !j.ContainsKey("max_completion_tokens"))
        {
            if (j["n_predict"] is JsonValue np && np.TryGetValue<long>(out var n) && n > 0) j["max_tokens"] = n;
            else if (arg.Entero("--n-predict", arg.Entero("--predict", -1)) is > 0 and var d) j["max_tokens"] = d;
        }
        else if (j["max_tokens"] is JsonValue mt && mt.TryGetValue<long>(out var m) && m <= 0) j.Remove("max_tokens");       // -1 = no limit
        // -s: the seed of the requests that set none (-1 = a random one each time, as in llama.cpp)
        if (!j.ContainsKey("seed") && long.TryParse(arg.Valor("--seed"), out var sd) && sd >= 0) j["seed"] = sd;
        // -j / -jf: a JSON schema for every answer of the requests that ask for no format
        if (!j.ContainsKey("response_format") && !j.ContainsKey("json_schema"))
        {
            var sch = arg.Valor("-j") ?? arg.Valor("--json-schema");
            if (sch == null && (arg.Valor("-jf") ?? arg.Valor("--json-schema-file")) is { } jf && File.Exists(jf)) sch = File.ReadAllText(jf);
            if (sch != null) try { j["response_format"] = new JsonObject { ["type"] = "json_schema", ["json_schema"] = new JsonObject { ["name"] = "schema", ["schema"] = JsonNode.Parse(sch) } }; } catch { }
        }
        // -l TOKEN+BIAS / TOKEN-BIAS (repeatable): the logit bias of the requests that set none; -inf bans the token
        if (!j.ContainsKey("logit_bias"))
        {
            var lb = new JsonObject();
            foreach (var (o, v) in arg.Lista)
                if (o is "-l" or "--logit-bias" && v != null && System.Text.RegularExpressions.Regex.Match(v, @"^(\d+)([+-].+)$") is { Success: true } m)
                {
                    var b2 = m.Groups[2].Value.Trim();
                    double val = b2.EndsWith("inf", StringComparison.OrdinalIgnoreCase) ? (b2.StartsWith('-') ? -100 : 100)
                               : double.TryParse(b2, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var d2) ? d2 : 0;
                    lb[m.Groups[1].Value] = val;
                }
            if (lb.Count > 0) j["logit_bias"] = lb;
        }
        if (arg.Valor("--chat-template-kwargs") is { } kw)
            try
            {
                var de = JsonNode.Parse(kw)!.AsObject(); var o = j["chat_template_kwargs"] as JsonObject; if (o == null) j["chat_template_kwargs"] = o = [];
                foreach (var (k, v) in de) if (!o.ContainsKey(k)) o[k] = v?.DeepClone();
            }
            catch { }
        if (arg.Valor("--reasoning-budget") is { } rb && long.TryParse(rb, out var b) && b >= 0)
        {
            if (b > 0) { if (!j.ContainsKey("reasoning_budget_tokens")) j["reasoning_budget_tokens"] = b; }
            else { if (j["chat_template_kwargs"] is not JsonObject o) j["chat_template_kwargs"] = o = []; if (!o.ContainsKey("enable_thinking")) o["enable_thinking"] = false; }
        }
    }

    private async Task HaciaStrata(HttpContext c, string p)
    {
        p = p.ToLowerInvariant() switch { "/chat/completions" or "/api/chat" => "/v1/chat/completions", "/responses" => "/v1/responses", var x => x };
        using var ms = new MemoryStream(); await c.Request.Body.CopyToAsync(ms, c.RequestAborted);
        var cuerpo = ms.ToArray();
        if (p == "/v1/messages/count_tokens") { await Pasar(c, st.Puerto, p, st.Clave, cuerpo); return; }
        if (JsonNode.Parse(cuerpo) is JsonObject j && p == "/v1/chat/completions") { PorDefecto(j); cuerpo = Encoding.UTF8.GetBytes(j.ToJsonString()); }

        long id = Entra(); JsonObject? tim = null;
        try
        {
            using var r = await Enviar(c, st.Puerto, p, st.Clave, cuerpo);
            Cabeceras(c, r);
            bool sse = r.Content.Headers.ContentType?.MediaType == "text/event-stream";
            await using var s = await r.Content.ReadAsStreamAsync(c.RequestAborted);
            var cola = new StringBuilder(); var dec = Encoding.UTF8.GetDecoder(); var ch = new char[33000];
            var buf = new byte[32768]; int n;
            while ((n = await s.ReadAsync(buf, c.RequestAborted)) > 0)
            {
                await c.Response.Body.WriteAsync(buf.AsMemory(0, n), c.RequestAborted); await c.Response.Body.FlushAsync(c.RequestAborted);
                cola.Append(ch, 0, dec.GetChars(buf, 0, n, ch, 0));
                if (sse && cola.Length > 200_000) cola.Remove(0, cola.Length - 100_000);               // only the end matters
            }
            tim = Tiempos(cola.ToString());
        }
        finally { Sale(id, tim); }
    }

    private static JsonObject? Tiempos(string t)
    {
        int i = t.LastIndexOf("\"timings\"", StringComparison.Ordinal); if (i < 0) return null;
        i = t.IndexOf('{', i); if (i < 0) return null;
        int f = t.IndexOf('}', i); if (f < 0) return null;
        try { return JsonNode.Parse(t[i..(f + 1)]) as JsonObject; } catch { return null; }
    }

    private long Entra() { var id = Interlocked.Increment(ref _tarea); _vivas[id] = true; Interlocked.Increment(ref _enCurso); _ = Seguir(id); return id; }

    /// <summary>When a request ends: counters, and the timing lines in the exact format of llama-server.</summary>
    private void Sale(long id, JsonObject? t)
    {
        _vivas.TryRemove(id, out _); Interlocked.Decrement(ref _enCurso);
        if (t == null) { Reg.Linea($"slot      release: id  0 | task {id} | stop processing (sin tiempos)"); return; }
        double D(string k) => t[k] is JsonValue v && v.TryGetValue<double>(out var x) ? x : 0;
        double pn = D("prompt_n"), pm = D("prompt_ms"), gn = D("predicted_n"), gm = D("predicted_ms"), dn = D("draft_n"), da = D("draft_n_accepted");
        lock (_l) { _pTok += pn; _pSeg += pm / 1000; _gTok += gn; _gSeg += gm / 1000; if (pm > 0) _ultP = pn * 1000 / pm; if (gm > 0) _ultG = gn * 1000 / gm; }
        string F(double x) => x.ToString("0.00", Inv);
        string L(string q, double ms, double n) => $"slot print_timing: id  0 | task {id} | {q} time = {F(ms).PadLeft(10)} ms / {n.ToString("0", Inv).PadLeft(5)} tokens ({F(n > 0 ? ms / n : 0).PadLeft(8)} ms per token, {F(ms > 0 ? n * 1000 / ms : 0).PadLeft(8)} tokens per second)";
        Reg.Linea(L("prompt eval", pm, pn)); Reg.Linea(L("       eval", gm, gn));
        if (dn > 0) Reg.Linea($"slot print_timing: id  0 | task {id} | draft acceptance rate = {(da / dn).ToString("0.00000", Inv)} ({da.ToString("0", Inv)} accepted / {dn.ToString("0", Inv)} generated)");
        Reg.Linea($"slot      release: id  0 | task {id} | stop processing");
    }

    /// <summary>While a long prompt is read, prints the progress as llama-server does.</summary>
    private async Task Seguir(long id)
    {
        try
        {
            while (true)
            {
                await Task.Delay(1000); if (!_vivas.ContainsKey(id) || _vivas.Keys.Min() != id) { if (!_vivas.ContainsKey(id)) return; continue; }
                var v = (await Estado())?["live"] as JsonObject; if (v == null) continue;
                double? N(string k) => v[k] is JsonValue x && x.TryGetValue<double>(out var d) ? d : null;
                if (N("prompt_total") is { } tot && N("prompt_read") is { } le && tot > 0 && le < tot && (N("generated") ?? 0) == 0)
                    Reg.Linea($"slot print_timing: id  0 | task {id} | prompt processing, n_tokens = {le.ToString("0", Inv)}, progress = {(le / tot).ToString("0.00", Inv)}, t = {(N("elapsed_s") ?? 0).ToString("0.00", Inv)} s / {(N("prefill_tok_s_mean") ?? 0).ToString("0.00", Inv)} tokens per second");
            }
        }
        catch { }
    }

    private async Task<JsonObject?> Estado()
    {
        using var m = new HttpRequestMessage(HttpMethod.Get, $"http://127.0.0.1:{st.Puerto}/metrics"); m.Headers.TryAddWithoutValidation("Authorization", "Bearer " + st.Clave); m.Headers.TryAddWithoutValidation("Accept", "application/json");
        using var t = new CancellationTokenSource(3000);
        using var r = await _http.SendAsync(m, t.Token);
        return JsonNode.Parse(await r.Content.ReadAsStringAsync(t.Token)) as JsonObject;
    }

    // ------------------------------------------------------------ /metrics, /slots, /props in the llama.cpp format
    private async Task Metricas(HttpContext c)
    {
        double cola = 0; try { cola = (await Estado())?["live"]?["queued"]?.GetValue<double>() ?? 0; } catch { }
        var s = new StringBuilder();
        void M(string n, string tipo, string que, double v) => s.Append($"# HELP llamacpp:{n} {que}\n# TYPE llamacpp:{n} {tipo}\nllamacpp:{n} {v.ToString("0.######", Inv)}\n");
        lock (_l)
        {
            M("prompt_tokens_total", "counter", "Number of prompt tokens processed.", _pTok); M("prompt_seconds_total", "counter", "Prompt process time", _pSeg);
            M("tokens_predicted_total", "counter", "Number of generation tokens processed.", _gTok); M("tokens_predicted_seconds_total", "counter", "Predict process time", _gSeg);
            M("prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s.", _ultP); M("predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s.", _ultG);
        }
        M("requests_processing", "gauge", "Number of requests processing.", Math.Max(0, _enCurso - cola)); M("requests_deferred", "gauge", "Number of requests deferred.", cola);
        c.Response.ContentType = "text/plain; version=0.0.4"; await c.Response.WriteAsync(s.ToString());
    }

    private async Task Slots(HttpContext c)
    {
        var e = await Estado(); var sal = new JsonArray(); var v = e?["live"] as JsonObject;
        double N(JsonNode? o, params string[] ks) { foreach (var k in ks) if (o?[k] is JsonValue x && x.TryGetValue<double>(out var d)) return d; return 0; }
        JsonObject U(int id, bool ocup, double prompt, double gen) => new()
        {
            ["id"] = id, ["n_ctx"] = st.CtxPorSlot, ["speculative"] = st.Slots == 1, ["is_processing"] = ocup, ["n_prompt_tokens"] = (long)prompt,
            ["next_token"] = new JsonArray(new JsonObject { ["has_next_token"] = ocup, ["n_remain"] = -1, ["n_decoded"] = (long)gen }),
        };
        if (v?["slots"] is JsonArray ss && ss.Count > 0)
        {
            // a request that runs alone does not use a batch slot: it is shown in the first idle one
            bool sola = N(v, "outside_slots") - N(v, "waiting") > 0 && (v["state"]?.ToString() ?? "idle") != "idle" && ss.All(x => (x?["state"]?.ToString() ?? "idle") == "idle");
            foreach (var s in ss)
                if (sola) { sola = false; sal.Add(U((int)N(s, "slot", "id"), true, N(v, "prompt_tokens", "prompt_total"), N(v, "generated"))); }
                else sal.Add(U((int)N(s, "slot", "id"), (s?["state"]?.ToString() ?? "idle") != "idle", N(s, "prompt_tokens", "held_tokens"), N(s, "generated")));
        }
        else
            for (int i = 0; i < st.Slots; i++) sal.Add(i == 0 ? U(0, (v?["state"]?.ToString() ?? "idle") != "idle", N(v, "prompt_tokens", "prompt_total"), N(v, "generated")) : U(i, false, 0, 0));
        await Json(c, 200, sal.ToJsonString());
    }

    private async Task Props(HttpContext c)
    {
        JsonObject j = [];
        if (AuxListo)
            try
            {
                using var m = new HttpRequestMessage(HttpMethod.Get, $"http://127.0.0.1:{PuertoAux}/props"); m.Headers.TryAddWithoutValidation("Authorization", "Bearer " + ClaveAux);
                using var r = await _http.SendAsync(m, c.RequestAborted); j = JsonNode.Parse(await r.Content.ReadAsStringAsync()) as JsonObject ?? [];
            }
            catch { }
        if (j["default_generation_settings"] is not JsonObject d) j["default_generation_settings"] = d = [];
        d["n_ctx"] = st.CtxPorSlot; j["total_slots"] = st.Slots; j["model_path"] = st.Modelo; j["model_alias"] = st.Alias; j["is_sleeping"] = false;
        j["modalities"] = new JsonObject { ["vision"] = st.Imagenes, ["audio"] = false, ["video"] = false }; j["motor"] = "strata";
        await Json(c, 200, j.ToJsonString());
    }

    // ------------------------------------------------------------ /completion: Strata only speaks chat
    /// <summary>A prompt already rendered with the template (from /apply-template) is split into messages again; plain text becomes a user message.</summary>
    internal static (JsonArray mensajes, bool pensar) Mensajes(string p)
    {
        var a = new JsonArray(); bool pensar = false;
        if (!p.Contains("<|im_start|>")) { a.Add(new JsonObject { ["role"] = "user", ["content"] = p }); return (a, false); }
        foreach (var t in p.Split("<|im_start|>").Skip(1))
        {
            int n = t.IndexOf('\n'); var rol = (n < 0 ? t : t[..n]).Trim(); var x = n < 0 ? "" : t[(n + 1)..]; int f = x.IndexOf("<|im_end|>", StringComparison.Ordinal);
            if (f < 0) { pensar = x.Contains("<think>") && !x.Contains("</think>"); var pre = Regex.Replace(x, @"^\s*<think>[\s\S]*?(</think>\s*|$)", ""); if (pre.Trim().Length > 0) a.Add(new JsonObject { ["role"] = "assistant", ["content"] = pre }); break; }
            x = x[..f];
            if (rol == "system" && x.StartsWith("Reasoning effort is set to")) { x = Regex.Replace(x, @"^Reasoning effort is set to \w+\.\s*", ""); if (x.Length == 0) continue; }
            if (rol == "assistant") x = Regex.Replace(x, @"^\s*<think>[\s\S]*?</think>\s*", "");
            a.Add(new JsonObject { ["role"] = rol is "system" or "user" or "assistant" ? rol : "user", ["content"] = x });
        }
        if (a.Count == 0 || a.All(m => (string?)m!["role"] == "system")) a.Add(new JsonObject { ["role"] = "user", ["content"] = p });
        return (a, pensar);
    }

    private async Task Completar(HttpContext c, bool openai)
    {
        var e = await JsonNode.ParseAsync(c.Request.Body, cancellationToken: c.RequestAborted) as JsonObject ?? [];
        string prompt;
        if (e["prompt"] is JsonValue pv && pv.TryGetValue<string>(out var ps)) prompt = ps;
        else if (e["prompt"] is JsonArray pa && AuxListo)
        {
            if (pa.Count == 1 && pa[0] is JsonValue u && u.TryGetValue<string>(out var s1)) prompt = s1;
            else
            {
                using var m = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{PuertoAux}/detokenize") { Content = new StringContent(new JsonObject { ["tokens"] = pa.DeepClone() }.ToJsonString(), Encoding.UTF8, "application/json") };
                m.Headers.TryAddWithoutValidation("Authorization", "Bearer " + ClaveAux);
                using var r0 = await _http.SendAsync(m, c.RequestAborted); prompt = (string?)JsonNode.Parse(await r0.Content.ReadAsStringAsync())?["content"] ?? "";
            }
        }
        else { await Json(c, 400, "{\"error\":{\"code\":400,\"message\":\"missing prompt\",\"type\":\"invalid_request_error\"}}"); return; }

        var (msg, pensar) = Mensajes(prompt); bool flujo = e["stream"]?.GetValueKind() == JsonValueKind.True;
        var j = new JsonObject { ["messages"] = msg, ["stream"] = true, ["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = pensar } };
        foreach (var k in new[] { "temperature", "top_p", "top_k", "min_p", "seed", "stop", "repeat_penalty", "presence_penalty", "frequency_penalty", "n_predict", "max_tokens", "cache_prompt", "logit_bias" })
            if (e[k] is { } v) j[k] = v.DeepClone();
        if (j["stop"] is JsonArray { Count: 0 }) j.Remove("stop");
        PorDefecto(j); j.Remove("n_predict");

        long id = Entra(); JsonObject? tim = null; var todo = new StringBuilder(); string fin = "stop";
        try
        {
            using var m = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{st.Puerto}/v1/chat/completions") { Content = new StringContent(j.ToJsonString(), Encoding.UTF8, "application/json") };
            m.Headers.TryAddWithoutValidation("Authorization", "Bearer " + st.Clave);
            using var r = await _http.SendAsync(m, HttpCompletionOption.ResponseHeadersRead, c.RequestAborted);
            if (!r.IsSuccessStatusCode) { await Json(c, (int)r.StatusCode, await r.Content.ReadAsStringAsync(c.RequestAborted)); return; }
            if (flujo) { c.Response.ContentType = "text/event-stream"; c.Response.Headers.CacheControl = "no-cache"; }
            async Task Trozo(JsonObject o) { await c.Response.WriteAsync("data: " + o.ToJsonString() + "\n\n", c.RequestAborted); await c.Response.Body.FlushAsync(c.RequestAborted); }
            JsonObject Oa(string t, string? f) => new() { ["object"] = "text_completion", ["model"] = st.Alias, ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["text"] = t, ["finish_reason"] = f }) };
            using var lec = new StreamReader(await r.Content.ReadAsStreamAsync(c.RequestAborted), Encoding.UTF8);
            while (await lec.ReadLineAsync(c.RequestAborted) is { } l)
            {
                if (!l.StartsWith("data: {")) continue;
                var o = JsonNode.Parse(l[6..]); if (o?["timings"] is JsonObject t) tim = t;
                if (o?["error"] is { } er) { if (!c.Response.HasStarted) await Json(c, 500, o.ToJsonString()); return; }
                var ch = o?["choices"]?[0]; if ((string?)ch?["finish_reason"] is { } fr) fin = fr;
                var x = ((string?)ch?["delta"]?["reasoning_content"] ?? "") + ((string?)ch?["delta"]?["content"] ?? "");
                if (x.Length == 0) continue;
                todo.Append(x);
                if (flujo) await Trozo(openai ? Oa(x, null) : new JsonObject { ["index"] = 0, ["content"] = x, ["tokens"] = new JsonArray(), ["stop"] = false, ["id_slot"] = 0 });
            }
            double D(string k) => tim?[k] is JsonValue v && v.TryGetValue<double>(out var d) ? d : 0;
            JsonObject f2;
            if (openai) { f2 = Oa(flujo ? "" : todo.ToString(), fin); f2["usage"] = new JsonObject { ["prompt_tokens"] = D("prompt_n") + D("cache_n"), ["completion_tokens"] = D("predicted_n"), ["total_tokens"] = D("prompt_n") + D("cache_n") + D("predicted_n") }; }
            else f2 = new JsonObject
            {
                ["index"] = 0, ["content"] = flujo ? "" : todo.ToString(), ["tokens"] = new JsonArray(), ["id_slot"] = 0, ["stop"] = true, ["model"] = st.Alias, ["tokens_predicted"] = (long)D("predicted_n"),
                ["tokens_evaluated"] = (long)(D("prompt_n") + D("cache_n")), ["tokens_cached"] = (long)D("cache_n"), ["truncated"] = false, ["stop_type"] = fin == "length" ? "limit" : "eos", ["stopping_word"] = "",
            };
            if (tim != null) f2["timings"] = tim.DeepClone();
            if (flujo) { await Trozo(f2); if (openai) await c.Response.WriteAsync("data: [DONE]\n\n"); } else await Json(c, 200, f2.ToJsonString());
        }
        finally { Sale(id, tim); }
    }
}
