/* ==========================================================================
   DynaSlice Edge LLM Demo Console — Interactive Frontend Logic
   SSE Token Streaming • Live Telemetry • Benchmark Charts • Bit-Slice Sim
   ========================================================================== */

(() => {
  "use strict";

  const I18N = {
    vi: {
      "nav.studio": "Inference Studio",
      "nav.benchmarks": "Benchmarks",
      "nav.visualizer": "Cách hoạt động",
      "nav.deploy": "Weights & Deploy",
      "studio.baseNote": "Base model (dùng template cho Q&A)",
      "studio.graphNote": "1 CUDA Graph / token (Greedy • Top-P • Top-K • Min-P)",
      "studio.smemNote": "(48 KB GQA smem)",
      "dec.title": "Chiến lược giải mã (Decoder)",
      "dec.repPenalty": "Repetition Penalty",
      "dec.seed": "Seed (tùy chọn)",
      "dec.greedyFast": "GPU argmax trong CUDA Graph • 0 overhead • Khớp 32/32 benchmark",
      "studio.simBanner": "Chế độ mô phỏng từ số liệu đo thật (smoke.json & manifest) — tự động chạy CUDA thật khi triển khai trên Jetson.",
      "studio.promptTitle": "Cấu hình Prompt & Template",
      "studio.promptSub": "Chọn mẫu phù hợp cho base model hoặc nhập trực tiếp",
      "studio.presets": "Mẫu nhanh:",
      "studio.shortcut": "Phím tắt:",
      "studio.previewSummary": "Xem chuỗi Prompt thực tế gửi vào engine",
      "studio.maxTokens": "Max New Tokens",
      "studio.stopStrings": "Stop Sequences (phân tách dấu phẩy)",
      "studio.powerHint": "Đo công suất toàn mạch (W, J/tok)",
      "studio.runBtn": "Chạy Greedy Decode",
      "studio.stopBtn": "Dừng",
      "studio.clearBtn": "Xóa",
      "studio.loadBtn": "Nạp CUDA Engine",
      "studio.loadedBtn": "Engine đã sẵn sàng",
      "studio.loadingBtn": "Đang nạp engine...",
      "studio.outputTitle": "Đầu ra Streaming thời gian thực",
      "studio.verifiedSmoke": "Khớp Smoke Test gốc",
      "studio.ctxLabel": "Bộ nhớ ngữ cảnh KV Cache (giới hạn 48 KB smem)",
      "studio.placeholder": "Chọn một mẫu nhanh (ví dụ Smoke Test: Natalia Clips) hoặc nhập prompt rồi nhấn “Chạy Greedy Decode” để xem token streaming và thông số phần cứng Jetson.",
      "studio.historyTitle": "Lịch sử phiên chạy (nhấn để xem lại)",
      "tpl.math": "Math Q&A",
      "tpl.code": "Python Code",
      "tpl.fewshot": "Few-Shot Q&A",
      "tpl.raw": "Raw Base",
      "kpi.speed": "Tốc độ Decode",
      "kpi.bits": "Bit đọc thực tế (Body)",
      "kpi.energy": "Năng lượng toàn mạch",
      "kpi.memory": "Bộ nhớ GPU / DRAM",
      "tel.sparkTitle": "Biểu đồ tốc độ Token thời gian thực",
      "tel.sparkSub": "So với đường chuẩn Jetson (21.16 smoke / 18.53 KV-512)",
      "tel.bwTitle": "Hiệu quả Bit-Width / Băng thông đọc",
      "tel.bwSub": "Số bit đọc từ DRAM trên mỗi trọng số mỗi token",
      "tel.rawTitle": "Thông số đo từ dynaslice/runner.py",
      "tel.rawSub": "Đang hiển thị số liệu chuẩn từ smoke.json",
      "bench.heading": "Kết quả thực nghiệm trên NVIDIA Jetson Orin Nano Super",
      "bench.desc": "Toàn bộ thông số được đọc trực tiếp từ bundle_manifest.json, smoke.json và kết quả đánh giá 3 calibration seeds của dự án DynaSlice.",
      "bench.accTitle": "Chất lượng mô hình: DynaSlice@2.5 vs FP16",
      "bench.accSub": "Greedy decoding, 256 new tokens, trung bình ± SD trên 3 seeds (bundle là seed 0)",
      "bench.hwTitle": "Hiệu năng & Năng lượng trên mạch Jetson",
      "bench.hwSub": "So sánh Benchmark (KV depth 512–543) và Smoke Test (128 new tokens)",
      "bench.fidTitle": "Kiểm chứng độ chính xác số học (CUDA vs PyTorch T4)",
      "bench.fidSub": "Kiểm tra chéo từng lớp và khớp 100% đầu ra greedy trên Jetson",
      "bench.quantTitle": "Thông số lượng tử hóa Off-Device (Tesla T4)",
      "bench.quantSub": "Calibration 64×512 WikiText-2 train • Thời gian nén 659.6 giây",
      "viz.heading": "Mô phỏng trực quan cơ chế DynaSlice & CUDA Graph",
      "viz.desc": "Minh họa trực tiếp cách kernel prologue_ds_k phân bổ động độ sâu 0 / 2 / 4 / 6 bit trên từng nhóm 128 kênh kích hoạt, giúp giảm ~6.4× băng thông đọc DRAM.",
      "viz.simTitle": "Bộ mô phỏng 1 nhóm 128 kênh (prologue_ds_k • gemv_cm_k)",
      "viz.simSub": "32 kênh đầu (25.08% = n_heavy) được phép đọc tới 6-bit (W_r2); các kênh còn lại giới hạn tối đa 4-bit; kênh có score thấp bị bỏ qua (0-bit) nhờ warp ballot compaction.",
      "viz.nextTok": "Sinh Token kế tiếp",
      "viz.autoPlay": "Tự động chạy",
      "viz.pausePlay": "Tạm dừng",
      "viz.budgetLabel": "Ngân sách bit đọc mục tiêu (bits/weight)",
      "viz.outlierLabel": "Mức tập trung Outlier (Top-5% năng lượng ~60.3%)",
      "viz.skip": "Bỏ qua",
      "viz.pipeTitle": "Kiến trúc 1 CUDA Graph / Token (engine.py & kernels.cu)",
      "viz.pipeSub": "Nhấn vào từng khối kernel để xem chi tiết cấu trúc thực thi trên Jetson sm_87",
      "dep.heading": "Kiểm tra Weights & Hướng dẫn chạy trên Jetson",
      "dep.desc": "Trạng thái môi trường hiện tại, mã kiểm tra SHA-256 của 12 tệp bundle và lệnh khởi chạy chính thức trên Jetson Orin Nano.",
      "dep.envTitle": "Chẩn đoán môi trường hiện tại",
      "dep.envSub": "Tự động nhận diện CUDA / PyTorch / trọng số để chuyển đổi Live ↔ Simulation",
      "dep.cmdTitle": "Khởi chạy nhanh trên Jetson Orin Nano",
      "dep.cmdSub": "Sử dụng đúng venv ~/.cache/dynaslice-venv, không cần cài thêm thư viện web",
      "dep.cmdUi": "1. Chạy giao diện Demo Web UI (khuyên dùng)",
      "dep.cmdCli": "2. Chạy dòng lệnh CLI (dynaslice/runner.py)",
      "dep.manifestTitle": "Danh mục tệp & SHA-256 (dynaslice/bundle_manifest.json)",
    },
    en: {
      "nav.studio": "Inference Studio",
      "nav.benchmarks": "Benchmarks",
      "nav.visualizer": "How It Works",
      "nav.deploy": "Weights & Deploy",
      "studio.baseNote": "Base model (uses prompt templates for Q&A)",
      "studio.graphNote": "1 CUDA Graph / token (Greedy • Top-P • Top-K • Min-P)",
      "studio.smemNote": "(48 KB GQA smem)",
      "dec.title": "Decoding Strategy (Decoder)",
      "dec.repPenalty": "Repetition Penalty",
      "dec.seed": "Seed (optional)",
      "dec.greedyFast": "On-GPU argmax inside CUDA Graph • 0 overhead • 32/32 benchmark match",
      "studio.simBanner": "Simulation / Replay mode grounded in real Jetson measurements (smoke.json & manifest) — switches to live CUDA automatically on Jetson.",
      "studio.promptTitle": "Prompt & Base-Model Template",
      "studio.promptSub": "Choose a structured wrapper for Qwen2.5-3B base or edit raw text directly",
      "studio.presets": "Quick Presets:",
      "studio.shortcut": "Shortcut:",
      "studio.previewSummary": "Inspect exact compiled prompt sent to engine",
      "studio.maxTokens": "Max New Tokens",
      "studio.stopStrings": "Stop Sequences (comma-separated)",
      "studio.powerHint": "Sample whole-board power (W, J/tok)",
      "studio.runBtn": "Run Greedy Decode",
      "studio.stopBtn": "Stop",
      "studio.clearBtn": "Clear",
      "studio.loadBtn": "Load CUDA Engine",
      "studio.loadedBtn": "Engine Ready",
      "studio.loadingBtn": "Loading Engine...",
      "studio.outputTitle": "Real-Time Streaming Output",
      "studio.verifiedSmoke": "Verified Smoke Replay",
      "studio.ctxLabel": "KV Cache Context Capacity (48 KB smem cap)",
      "studio.placeholder": "Pick a quick preset (e.g. Smoke Test: Natalia Clips) or enter a prompt and click “Run Greedy Decode” to watch live token streaming and Jetson hardware telemetry.",
      "studio.historyTitle": "Session Run History (click to inspect)",
      "tpl.math": "Math Q&A",
      "tpl.code": "Python Code",
      "tpl.fewshot": "Few-Shot Q&A",
      "tpl.raw": "Raw Base",
      "kpi.speed": "Decode Throughput",
      "kpi.bits": "Body Read Bitrate",
      "kpi.energy": "Whole-Board Energy",
      "kpi.memory": "GPU / Board Memory",
      "tel.sparkTitle": "Real-Time Decode Throughput",
      "tel.sparkSub": "Compared against Jetson baselines (21.16 smoke / 18.53 KV-512)",
      "tel.bwTitle": "Bit-Width & DRAM Bandwidth Efficiency",
      "tel.bwSub": "Effective weight bits fetched from DRAM per token",
      "tel.rawTitle": "Raw dynaslice/runner.py Telemetry",
      "tel.rawSub": "Showing verified Jetson baseline from smoke.json",
      "bench.heading": "Measured Results on NVIDIA Jetson Orin Nano Super",
      "bench.desc": "All figures are loaded directly from bundle_manifest.json, smoke.json, and the project's 3-seed downstream accuracy evaluation.",
      "bench.accTitle": "Model Quality: DynaSlice@2.5 vs FP16",
      "bench.accSub": "Greedy decoding, 256 new tokens, mean ± SD across 3 calibration seeds (bundle is seed 0)",
      "bench.hwTitle": "Jetson Hardware Performance & Energy",
      "bench.hwSub": "Comparing Benchmark (KV depth 512–543) and Smoke Test (128 new tokens)",
      "bench.fidTitle": "Numerical Fidelity Verification (CUDA vs PyTorch T4)",
      "bench.fidSub": "Per-layer probe validation & 100% greedy token agreement on Jetson",
      "bench.quantTitle": "Off-Device Quantizer Telemetry (Tesla T4)",
      "bench.quantSub": "Calibration 64×512 WikiText-2 train • Quantization time 659.6 s",
      "viz.heading": "Interactive DynaSlice Bit-Plane & CUDA Graph Explorer",
      "viz.desc": "Visualize how prologue_ds_k dynamically assigns 0 / 2 / 4 / 6-bit read depths per 128-channel activation group, cutting DRAM weight reads by ~6.4×.",
      "viz.simTitle": "128-Channel Group Bit-Plane Simulator (prologue_ds_k • gemv_cm_k)",
      "viz.simSub": "First 32 channels (25.08% = n_heavy) can reach 6-bit residual (W_r2); remaining channels cap at 4-bit; low-score channels drop to 0-bit via warp ballot compaction.",
      "viz.nextTok": "Simulate Next Token",
      "viz.autoPlay": "Auto-Play",
      "viz.pausePlay": "Pause",
      "viz.budgetLabel": "Target Read Bit Budget (bits/weight)",
      "viz.outlierLabel": "Outlier Concentration (Top-5% energy ~60.3%)",
      "viz.skip": "Skipped",
      "viz.pipeTitle": "Single-Token CUDA Graph Pipeline (engine.py & kernels.cu)",
      "viz.pipeSub": "Click any kernel stage to inspect its exact execution design on Jetson sm_87",
      "dep.heading": "Weights Checklist & Jetson Deployment Guide",
      "dep.desc": "Live host diagnostics, SHA-256 verification inventory of all 12 bundle files, and exact Jetson Orin Nano launch commands.",
      "dep.envTitle": "Current Host Diagnostics",
      "dep.envSub": "Automatically detects CUDA / PyTorch / weights to choose Live vs Simulation mode",
      "dep.cmdTitle": "Quick Start on Jetson Orin Nano",
      "dep.cmdSub": "Runs inside ~/.cache/dynaslice-venv with zero extra web dependencies",
      "dep.cmdUi": "1. Launch Demo Web UI (recommended)",
      "dep.cmdCli": "2. Run CLI directly (dynaslice/runner.py)",
      "dep.manifestTitle": "Bundle File Inventory & SHA-256 (dynaslice/bundle_manifest.json)",
    },
  };

  const PIPELINE_STAGES = [
    {
      id: "embed",
      tag: "Input",
      title: "embed_k",
      sub: "FP16 Token Lookup",
      detail_vi: "Nạp hàng embedding FP16 của token hiện tại <code>tok[0]</code> vào vector trạng thái ẩn <code>h[D]</code> trên GPU (không cần CPU chuyển đổi trong CUDA Graph).",
      detail_en: "Copies the FP16 embedding row for current token <code>tok[0]</code> into hidden state <code>h[D]</code> inside the CUDA graph with zero host sync.",
    },
    {
      id: "rmsnorm",
      tag: "×36 Layers",
      title: "rmsnorm_k",
      sub: "1024-thread warp reduce",
      detail_vi: "Chuẩn hóa Qwen2RMSNorm bằng warp-shuffle reduction (<code>__shfl_xor_sync</code>) theo công thức <code>w * fp16(x * rsqrt(mean(x²) + eps))</code> trong đúng 1 block 1024 luồng.",
      detail_en: "Computes Qwen2RMSNorm via warp-shuffle reduction (<code>__shfl_xor_sync</code>) as <code>w * fp16(x * rsqrt(mean(x²) + eps))</code> in a single 1024-thread block.",
    },
    {
      id: "prologue",
      tag: "DynaSlice Core",
      title: "prologue_ds_k",
      sub: "0/2/4/6b + Ballot Compact",
      detail_vi: "Lõi đột phá của DynaSlice: với mỗi nhóm 128 kênh, tính <code>x_eq = x[perm[j]] * inv_eq_d</code> và điểm <code>s = |x_eq| * col_gamma</code>, đối chiếu ngưỡng hull để gán độ sâu <code>{0, 2, 4, 6}</code> (kênh ≥ <code>n_heavy</code> giới hạn 4-bit), nén các kênh <code>dep > 0</code> bằng <code>__ballot_sync</code> + <code>__popc</code> và cộng vào bộ đếm <code>meter</code>.",
      detail_en: "DynaSlice core: per 128-channel group, computes <code>x_eq = x[perm[j]] * inv_eq_d</code> and score <code>s = |x_eq| * col_gamma</code>, selects depth <code>{0, 2, 4, 6}</code> via hull thresholds (channels ≥ <code>n_heavy</code> capped at 4-bit), compacts active channels with <code>__ballot_sync</code> + <code>__popc</code>, and updates hardware <code>meter</code>.",
    },
    {
      id: "gemv_cm",
      tag: "Sparse GEMV",
      title: "gemv_cm_k<0>",
      sub: "Column-Major Bit-Planes",
      detail_vi: "Nhân ma trận–vector thưa theo cột: mỗi luồng xử lý 16 hàng đầu ra, chỉ tải đúng các bit-plane cần thiết (<code>W_s2</code> cho 2b; thêm <code>W_b2, W_b3</code> cho 4b; thêm <code>W_r2</code> cho 6b) và giải mã trực tiếp qua bảng tra 24 phần tử <code>lut[24]</code> đặt trong shared memory.",
      detail_en: "Column-major sparse-input GEMV: each thread owns 16 output rows, fetching only active planes (<code>W_s2</code> for 2b; +<code>W_b2, W_b3</code> for 4b; +<code>W_r2</code> for 6b) and dequantizing via a 24-entry shared-memory <code>lut[24]</code>.",
    },
    {
      id: "attn",
      tag: "GQA Attention",
      title: "rope_kv_k + attn_k",
      sub: "48 KB Shared Mem Cap",
      detail_vi: "Áp dụng RoPE vào Q/K và ghi K/V vào KV cache; sau đó <code>attn_k</code> khởi chạy 1 block/KV head với <code>4 * grp * (hd + Lmax) ≤ 48 KB</code> shared memory — đây là lý do trực tiếp cho giới hạn <code>max_ctx = 1,408</code> trên Qwen2.5-3B.",
      detail_en: "Applies RoPE and appends K/V to cache; <code>attn_k</code> launches one block per KV head using <code>4 * grp * (hd + Lmax) ≤ 48 KB</code> shared memory — directly determining the <code>max_ctx = 1,408</code> context cap on Qwen2.5-3B.",
    },
    {
      id: "mlp",
      tag: "SwiGLU MLP",
      title: "gate/up + silu_mul + down",
      sub: "DynaSlice Packed Body",
      detail_vi: "Các lớp <code>gate_proj</code>, <code>up_proj</code>, <code>down_proj</code> đều dùng cùng cơ chế DynaSlice packed bit-planes + <code>silu_mul_k</code> và phép cộng residual trong <code>finalize_k</code>.",
      detail_en: "<code>gate_proj</code>, <code>up_proj</code>, and <code>down_proj</code> run through the same DynaSlice packed bit-plane path with fused <code>silu_mul_k</code> and residual accumulation in <code>finalize_k</code>.",
    },
    {
      id: "head",
      tag: "Output",
      title: "gemv_f16_k + argmax",
      sub: "FP16 LM Head → Next Tok",
      detail_vi: "Tầng <code>lm_head</code> giữ nguyên độ chính xác FP16 (tied embeddings, 16 bits/w) qua <code>gemv_f16_k</code> (1 warp/hàng), tính <code>argmax</code> ngay trên GPU ghi thẳng vào <code>tok</code> cho bước lặp CUDA Graph tiếp theo.",
      detail_en: "<code>lm_head</code> stays in FP16 (tied embeddings, 16 bits/w) via warp-per-row <code>gemv_f16_k</code>, followed by on-GPU <code>argmax</code> writing directly into <code>tok</code> for the next CUDA graph replay.",
    },
  ];

  const state = {
    lang: "vi",
    activeTab: "studio",
    templateMode: "math_qa",
    decoder: "greedy",
    status: null,
    project: null,
    isStreaming: false,
    abortCtrl: null,
    activePresetId: "smoke_natalia",
    lastStats: null,
    lastOutputText: "",
    sparkPoints: [],
    history: [],
    selectedPipeStage: "prologue",
    vizAutoTimer: null,
    vizChannels: [],
    vizTokenIdx: 1,
  };

  const $ = (id) => document.getElementById(id);
  const qsa = (sel) => Array.from(document.querySelectorAll(sel));

  function t(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._tid);
    showToast._tid = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function formatBytes(bytes) {
    if (bytes == null) return "—";
    if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
    if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
    if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`;
    return `${bytes} B`;
  }

  function estimateTokens(text) {
    if (!text) return 0;
    const chunks = text.match(/\w+|[^\w\s]|\s+/g) || [];
    return Math.max(1, Math.round(chunks.length * 0.62));
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function compilePrompt(rawInput, mode) {
    const trimmed = rawInput.trim();
    if (!trimmed) return "";
    if (mode === "math_qa") {
      if (/^Question:/i.test(trimmed)) {
        return /Answer:\s*$/i.test(trimmed) ? trimmed : `${trimmed} Answer:`;
      }
      return `Question: ${trimmed} Answer:`;
    }
    if (mode === "few_shot") {
      return (
        "Question: What is the main advantage of CUDA Graphs for batch-1 LLM decoding?\n" +
        "Answer: Capturing the entire decode step in a single CUDA Graph eliminates per-kernel CPU launch overhead, reducing token latency.\n\n" +
        "Question: Why does Qwen2.5-3B base need a prompt template for Q&A?\n" +
        "Answer: Because it is a pretrained base completion model rather than an instruction-tuned chat model, structured Q&A examples guide it to answer concisely.\n\n" +
        `Question: ${trimmed}\n` +
        "Answer:"
      );
    }
    return rawInput;
  }

  function defaultStopsForMode(mode) {
    if (mode === "math_qa") return "[Question], Question:";
    if (mode === "code") return "\\ndef , \\nclass , \\nif __name__";
    if (mode === "few_shot") return "\\nQuestion:, \\nQ:";
    return "";
  }

  function parseStopInput(str) {
    if (!str.trim()) return [];
    return str
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => s.replace(/\\n/g, "\n").replace(/\\t/g, "\t"));
  }

  function updatePromptPreview() {
    const raw = $("promptInput").value;
    const compiled = compilePrompt(raw, state.templateMode);
    const maxCtx = (state.status && state.status.max_ctx) || 1408;
    const est = estimateTokens(compiled);
    $("compiledPromptText").textContent = compiled || "(empty)";
    $("previewTemplateTag").textContent = state.templateMode;
    $("promptTokEstimate").textContent = `~${est.toLocaleString()} / ${maxCtx.toLocaleString()} tokens`;
    $("promptTokEstimate").style.color = est >= maxCtx - 16 ? "#fda4af" : "";
  }

  function applyLanguage(lang) {
    state.lang = lang;
    document.documentElement.lang = lang;
    qsa(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));
    qsa("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (k) el.textContent = t(k);
    });
    renderPresets();
    renderStatusUI();
    renderDecoderUI();
    if (state.project) {
      renderBenchmarksTab();
      renderDeployTab();
    }
    renderPipelineDetail();
    renderVisualizerMetrics();
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    qsa(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    qsa(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabId}`);
    });
    if (tabId !== "visualizer" && state.vizAutoTimer) {
      toggleVizAutoPlay(false);
    }
  }

  async function loadInitialData() {
    try {
      const [statusRes, projRes] = await Promise.all([
        fetch("/api/status").then((r) => r.json()),
        fetch("/api/project-info").then((r) => r.json()),
      ]);
      state.status = statusRes;
      state.project = projRes;

      renderStatusUI();
      renderPresets();
      selectPreset("smoke_natalia", false);
      renderDecoderUI();

      const smokeStats = (projRes.smoke && projRes.smoke.stats) || null;
      if (smokeStats) {
        state.lastStats = smokeStats;
        renderTelemetry(smokeStats, "SMOKE REF");
      }
      renderSparkline([]);
      renderBenchmarksTab();
      renderPipelineDiagram();
      initVisualizer();
      renderDeployTab();
    } catch (err) {
      console.error(err);
      showToast("Failed to connect to DynaSlice web server.");
    }
  }

  function renderStatusUI() {
    if (!state.status) return;
    const badge = $("modeBadge");
    const badgeText = $("modeBadgeText");
    const simInline = $("simNoticeInline");
    const loadBtn = $("loadModelBtn");
    const loadBtnText = $("loadModelBtnText");

    if (state.status.mode === "live") {
      badge.className = "status-pill status-live";
      const st = state.status.model_state;
      badgeText.textContent =
        st === "ready"
          ? `LIVE JETSON CUDA (${state.status.load_s || "—"}s)`
          : st === "loading"
          ? "LOADING CUDA GRAPH..."
          : "LIVE JETSON • IDLE";
      simInline.classList.add("hidden");
      if (st === "ready") {
        loadBtn.disabled = true;
        loadBtnText.textContent = `${t("studio.loadedBtn")} (${state.status.load_s}s)`;
      } else if (st === "loading") {
        loadBtn.disabled = true;
        loadBtnText.textContent = t("studio.loadingBtn");
      } else {
        loadBtn.disabled = false;
        loadBtnText.textContent = t("studio.loadBtn");
      }
    } else {
      badge.className = "status-pill status-sim";
      badgeText.textContent = state.lang === "vi" ? "MÔ PHỎNG (SIMULATION)" : "SIMULATION MODE";
      simInline.classList.remove("hidden");
      loadBtn.disabled = true;
      loadBtnText.textContent = state.lang === "vi" ? "Sim Mode (Sẵn sàng)" : "Sim Mode (Ready)";
    }
  }

  function renderPresets() {
    if (!state.project) return;
    const wrap = $("presetChips");
    wrap.innerHTML = "";
    (state.project.presets || []).forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-chip${state.activePresetId === p.id ? " active" : ""}`;
      const label = state.lang === "vi" ? p.label_vi : p.label_en;
      btn.innerHTML = `${p.verified ? '<span class="preset-dot"></span>' : ""}${label}`;
      btn.addEventListener("click", () => selectPreset(p.id, true));
      wrap.appendChild(btn);
    });
  }

  function selectPreset(presetId, notify) {
    if (!state.project) return;
    const p = (state.project.presets || []).find((x) => x.id === presetId);
    if (!p) return;
    state.activePresetId = p.id;
    state.templateMode = p.template_mode;
    qsa("#templatePills .pill-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.template === state.templateMode)
    );
    $("promptInput").value = p.input;
    $("maxTokensRange").value = String(p.max_new_tokens || 128);
    $("maxTokensVal").textContent = String(p.max_new_tokens || 128);
    $("stopStringsInput").value = (p.stop || []).map((s) => s.replace(/\n/g, "\\n")).join(", ");
    renderPresets();
    updatePromptPreview();
    if (notify) {
      showToast(state.lang === "vi" ? `Đã nạp mẫu: ${p.label_vi}` : `Loaded preset: ${p.label_en}`);
    }
  }

  function setPhase(phase, label) {
    const pill = $("phaseBadge");
    pill.className = `phase-pill phase-${phase}`;
    pill.textContent = label || phase.toUpperCase();
  }

  function updateContextBar(promptTok, genTok) {
    const maxCtx = (state.status && state.status.max_ctx) || 1408;
    const total = promptTok + genTok;
    const pctPrompt = Math.min(100, (promptTok / maxCtx) * 100);
    const pctGen = Math.min(100 - pctPrompt, (genTok / maxCtx) * 100);
    const pctTotal = Math.min(100, (total / maxCtx) * 100);
    $("ctxPromptFill").style.width = `${pctPrompt.toFixed(2)}%`;
    $("ctxGenFill").style.width = `${pctGen.toFixed(2)}%`;
    $("ctxUsageText").textContent = `${promptTok} + ${genTok} / ${maxCtx.toLocaleString()} tokens (${pctTotal.toFixed(1)}%)`;
  }

  function getDecoderSummary(cfg) {
    const d = cfg.decoder || "greedy";
    if (d === "greedy") {
      return cfg.repetition_penalty > 1.0 ? `GREEDY • REP ${cfg.repetition_penalty.toFixed(2)}` : "GREEDY";
    }
    if (d === "top_p") {
      return `TOP-P ${cfg.top_p.toFixed(2)} • T=${cfg.temperature.toFixed(2)}`;
    }
    if (d === "top_k") {
      return `TOP-K ${cfg.top_k} • T=${cfg.temperature.toFixed(2)}`;
    }
    if (d === "min_p") {
      return `MIN-P ${cfg.min_p.toFixed(2)} • T=${cfg.temperature.toFixed(2)}`;
    }
    return `TEMP ${cfg.temperature.toFixed(2)}`;
  }

  function readDecoderConfig() {
    const seedRaw = $("seedInput").value.trim();
    return {
      decoder: state.decoder,
      temperature: parseFloat($("tempRange").value) || 0.7,
      top_k: parseInt($("topKRange").value, 10) || 0,
      top_p: parseFloat($("topPRange").value) || 0.9,
      min_p: parseFloat($("minPRange").value) || 0.05,
      repetition_penalty: parseFloat($("repPenaltyRange").value) || 1.0,
      seed: seedRaw === "" ? null : parseInt(seedRaw, 10),
    };
  }

  function renderDecoderUI() {
    const d = state.decoder;
    qsa("#decoderPills .dec-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.decoder === d)
    );

    const specs = (state.project && state.project.decoders) || [];
    const found = specs.find((x) => x.id === d);
    if (found) {
      $("decoderDesc").textContent = state.lang === "vi" ? found.desc_vi : found.desc_en;
    }

    const isGreedy = d === "greedy";
    $("paramTempWrap").classList.toggle("hidden", isGreedy);
    $("paramTopPWrap").classList.toggle("hidden", d !== "top_p");
    $("paramTopKWrap").classList.toggle("hidden", d !== "top_k" && d !== "top_p");
    $("paramMinPWrap").classList.toggle("hidden", d !== "min_p");
    $("paramSeedWrap").classList.toggle("hidden", isGreedy);
    $("greedyFastNote").classList.toggle("hidden", !isGreedy);

    const topKRange = $("topKRange");
    if (d === "top_k") {
      topKRange.min = "1";
      if (parseInt(topKRange.value, 10) < 1) topKRange.value = "40";
      $("topKLabel").textContent = "Top-K";
    } else if (d === "top_p") {
      topKRange.min = "0";
      $("topKLabel").textContent = "Top-K cap (0=off)";
    }

    $("tempVal").textContent = Number($("tempRange").value).toFixed(2);
    $("topPVal").textContent = Number($("topPRange").value).toFixed(2);
    $("topKVal").textContent = topKRange.value === "0" ? "off" : topKRange.value;
    $("minPVal").textContent = Number($("minPRange").value).toFixed(2);
    $("repPenaltyVal").textContent = Number($("repPenaltyRange").value).toFixed(2);

    const niceName = {
      greedy: "Greedy",
      top_p: "Top-P",
      top_k: "Top-K",
      min_p: "Min-P",
      temperature: "Temperature",
    }[d];
    $("runBtnLabel").textContent =
      state.lang === "vi" ? `Chạy ${niceName} Decode` : `Run ${niceName} Decode`;
    $("activeDecoderBadge").textContent = getDecoderSummary(readDecoderConfig());
  }

  async function runGeneration() {
    if (state.isStreaming) return;
    const rawInput = $("promptInput").value;
    const compiled = compilePrompt(rawInput, state.templateMode);
    if (!compiled.trim()) {
      showToast(state.lang === "vi" ? "Vui lòng nhập prompt trước khi chạy." : "Please enter a prompt first.");
      return;
    }

    const maxNew = parseInt($("maxTokensRange").value, 10) || 128;
    const stop = parseStopInput($("stopStringsInput").value);
    const power = $("powerToggle").checked;
    const decodeCfg = readDecoderConfig();

    state.isStreaming = true;
    state.abortCtrl = new AbortController();
    state.sparkPoints = [];
    state.lastOutputText = "";

    $("runBtn").disabled = true;
    $("stopBtn").disabled = false;
    $("outputPlaceholder").classList.add("hidden");
    $("outputContent").classList.remove("hidden");
    $("outputPromptEcho").textContent = compiled;
    $("outputGenerated").textContent = "";
    $("streamCursor").classList.remove("hidden");
    $("verifiedReplayBadge").classList.add("hidden");
    $("activeDecoderBadge").textContent = getDecoderSummary(decodeCfg);
    $("liveTokCount").textContent = "0";
    $("liveSpeed").textContent = "0.00";
    $("liveElapsed").textContent = "0.00";

    let promptTokens = estimateTokens(compiled);
    updateContextBar(promptTokens, 0);
    renderSparkline([]);
    setPhase("prefill", "PREFILL");

    try {
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: compiled,
          max_new_tokens: maxNew,
          stop,
          power,
          template_mode: state.templateMode,
          ...decodeCfg,
        }),
        signal: state.abortCtrl.signal,
      });

      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
        throw new Error(errJson.error || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });

        let idx;
        while ((idx = buf.indexOf("\n\n")) !== -1) {
          const rawEvent = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          handleSseFrame(rawEvent, {
            onPromptTokens: (pt) => {
              promptTokens = pt;
              updateContextBar(promptTokens, state.sparkPoints.length);
            },
            getPromptTokens: () => promptTokens,
            compiledPrompt: compiled,
          });
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        setPhase("error", "ERROR");
        showToast(`Error: ${err.message}`);
      }
    } finally {
      state.isStreaming = false;
      state.abortCtrl = null;
      $("runBtn").disabled = false;
      $("stopBtn").disabled = true;
      $("streamCursor").classList.add("hidden");
      refreshStatus();
    }
  }

  function handleSseFrame(rawEvent, ctx) {
    if (!rawEvent || rawEvent.startsWith(":")) return;
    let eventName = "message";
    const dataLines = [];
    for (const line of rawEvent.split("\n")) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    let data;
    try {
      data = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (eventName === "status") {
      if (data.prompt_tokens) ctx.onPromptTokens(data.prompt_tokens);
      if (data.phase === "loading") setPhase("loading", "LOADING ~37s");
      else if (data.phase === "prefill") setPhase("prefill", "PREFILL");
      else if (data.phase === "decoding") setPhase("decoding", "DECODING");
    } else if (eventName === "token") {
      state.lastOutputText += data.piece;
      $("outputGenerated").textContent = state.lastOutputText;
      const vp = $("outputViewport");
      vp.scrollTop = vp.scrollHeight;

      $("liveTokCount").textContent = String(data.token_index);
      $("liveSpeed").textContent = Number(data.avg_tok_s || 0).toFixed(2);
      $("liveElapsed").textContent = Number(data.elapsed_s || 0).toFixed(2);

      if (data.avg_tok_s > 0) {
        $("kpiTokS").textContent = Number(data.avg_tok_s).toFixed(2);
        $("kpiMsTok").textContent = `${(1000 / data.avg_tok_s).toFixed(1)} ms/tok • Streaming...`;
      }

      state.sparkPoints.push({
        idx: data.token_index,
        inst: data.inst_tok_s || data.avg_tok_s || 0,
        avg: data.avg_tok_s || 0,
      });
      renderSparkline(state.sparkPoints);
      updateContextBar(ctx.getPromptTokens(), data.token_index);
    } else if (eventName === "done") {
      const stopped = data.stopped_by || "done";
      setPhase(
        stopped === "user_abort" ? "error" : "done",
        stopped === "user_abort" ? "STOPPED" : stopped === "stop_string" ? "STOP HIT" : "DONE"
      );
      if (data.verified_smoke_replay) {
        $("verifiedReplayBadge").classList.remove("hidden");
      }
      if (data.stats) {
        state.lastStats = data.stats;
        const badgeLabel = data.simulated
          ? data.verified_smoke_replay
            ? "SMOKE VERIFIED"
            : "SIMULATED RUN"
          : "LIVE JETSON";
        renderTelemetry(data.stats, badgeLabel);
        updateContextBar(data.stats.prompt_tokens || ctx.getPromptTokens(), data.stats.new_tokens || 0);
        pushRunHistory({
          prompt: ctx.compiledPrompt,
          text: data.text || state.lastOutputText,
          stats: data.stats,
          spark: state.sparkPoints.slice(),
          badge: badgeLabel,
          verified: !!data.verified_smoke_replay,
        });
      }
    } else if (eventName === "error") {
      setPhase("error", "ERROR");
      showToast(data.message || "Generation error");
    }
  }

  async function stopGeneration() {
    try {
      await fetch("/api/generate/stop", { method: "POST" });
    } catch {
      // ignore
    }
  }

  async function preloadEngine() {
    const btn = $("loadModelBtn");
    const lbl = $("loadModelBtnText");
    btn.disabled = true;
    const started = Date.now();
    const timer = setInterval(() => {
      const s = ((Date.now() - started) / 1000).toFixed(1);
      lbl.textContent = `${t("studio.loadingBtn")} (${s}s)`;
    }, 300);
    try {
      const res = await fetch("/api/model/load", { method: "POST" });
      const data = await res.json();
      if (data.status) state.status = data.status;
      if (!data.ok) {
        showToast(data.error || "Failed to load CUDA engine");
      } else {
        showToast(`CUDA Engine ready in ${state.status.load_s}s`);
      }
    } catch (err) {
      showToast(`Load error: ${err.message}`);
    } finally {
      clearInterval(timer);
      renderStatusUI();
    }
  }

  async function refreshStatus() {
    try {
      state.status = await fetch("/api/status").then((r) => r.json());
      renderStatusUI();
    } catch {
      // ignore
    }
  }

  function pushRunHistory(entry) {
    state.history.unshift(entry);
    if (state.history.length > 8) state.history.pop();
    renderHistory();
  }

  function renderHistory() {
    const sec = $("historySection");
    const list = $("historyList");
    if (!state.history.length) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    $("historyCount").textContent = `${state.history.length} run${state.history.length > 1 ? "s" : ""}`;
    list.innerHTML = "";
    state.history.forEach((h, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";
      const snippet = h.prompt.replace(/\s+/g, " ").slice(0, 44);
      const decTag = (h.stats.decoder || "greedy").toUpperCase();
      const tps = h.stats.decode_tok_s != null ? `${h.stats.decode_tok_s} tok/s` : "—";
      const bits = h.stats.body_read_bits_per_w != null ? `${h.stats.body_read_bits_per_w.toFixed(2)} b/w` : "—";
      const jtok = h.stats.j_per_tok != null ? `${h.stats.j_per_tok.toFixed(3)} J/t` : "—";
      btn.innerHTML = `
        <div class="history-item-title">#${state.history.length - i} [${decTag}] ${escapeHtml(snippet)}</div>
        <div class="history-item-meta mono">${tps} • ${bits} • ${jtok}</div>
      `;
      btn.addEventListener("click", () => {
        $("outputPlaceholder").classList.add("hidden");
        $("outputContent").classList.remove("hidden");
        $("outputPromptEcho").textContent = h.prompt;
        $("outputGenerated").textContent = h.text;
        $("verifiedReplayBadge").classList.toggle("hidden", !h.verified);
        $("activeDecoderBadge").textContent = (h.stats.decoder || "greedy").toUpperCase();
        state.lastOutputText = h.text;
        state.lastStats = h.stats;
        renderTelemetry(h.stats, h.badge);
        renderSparkline(h.spark);
        updateContextBar(h.stats.prompt_tokens || 0, h.stats.new_tokens || 0);
      });
      list.appendChild(btn);
    });
  }

  function renderTelemetry(stats, sourceLabel) {
    if (!stats) return;
    const tps = stats.decode_tok_s;
    const bodyBits = stats.body_read_bits_per_w;
    const allBits = stats.all_read_bits_per_w;
    const storedBits = stats.stored_bits_per_body_w || 4.643;
    const jTok = stats.j_per_tok;
    const vddW = stats.vdd_in_w;
    const gpuGB = stats.gpu_peak_alloc_GB;
    const sysMB = stats.system_used_MB;

    $("kpiTokS").textContent = tps != null ? Number(tps).toFixed(2) : "—";
    const msTok = tps ? (1000 / tps).toFixed(1) : "—";
    const prefillStr = stats.prefill_s != null ? `Prefill ${stats.prefill_s}s` : "Prefill —";
    $("kpiMsTok").textContent = `${msTok} ms/tok • ${prefillStr}`;

    $("kpiBodyBits").textContent = bodyBits != null ? Number(bodyBits).toFixed(2) : "—";
    const ratio = bodyBits ? (16.0 / bodyBits).toFixed(1) : "—";
    $("kpiBitsCompare").textContent =
      state.lang === "vi"
        ? `Ngân sách 2.50 • giảm ${ratio}× vs FP16`
        : `Target 2.50 • ${ratio}× cut vs FP16`;

    $("kpiJTok").textContent = jTok != null ? Number(jTok).toFixed(3) : "—";
    $("kpiPowerW").textContent = vddW != null ? `VDD_IN ${Number(vddW).toFixed(2)} W` : "Tegrastats off / N/A";

    $("kpiGpuGB").textContent = gpuGB != null ? Number(gpuGB).toFixed(2) : "—";
    $("kpiBoardDram").textContent =
      sysMB != null
        ? `${state.lang === "vi" ? "DRAM mạch" : "Board DRAM"} ${Number(sysMB).toLocaleString()} / 8,192 MB`
        : "Unified DRAM";

    $("sparkSourceBadge").textContent = sourceLabel || "TELEMETRY";
    $("statsSourceNote").textContent =
      sourceLabel === "LIVE JETSON"
        ? state.lang === "vi"
          ? "Dữ liệu đo trực tiếp trên phần cứng Jetson"
          : "Live hardware telemetry from Jetson CUDA engine"
        : sourceLabel === "SMOKE VERIFIED" || sourceLabel === "SMOKE REF"
        ? state.lang === "vi"
          ? "Số liệu đo chuẩn từ dynaslice/smoke.json trên Jetson"
          : "Verified Jetson baseline metrics from dynaslice/smoke.json"
        : state.lang === "vi"
        ? "Số liệu ước lượng theo hồ sơ Jetson (Simulation mode)"
        : "Estimated from Jetson profile (Simulation mode)";

    const rows = [
      { name: "FP16 Baseline (Dense)", val: 16.0, color: "#475569", highlight: false },
      { name: "DynaSlice Stored (planes + scales + meta)", val: storedBits, color: "#818cf8", highlight: false },
      { name: "W4 Dense Quantization", val: 4.0, color: "#0284c7", highlight: false },
      { name: "All-Model Read (Body + FP16 LM Head)", val: allBits || 3.8, color: "#22d3ee", highlight: false },
      { name: "DynaSlice Active Body Read (Metered)", val: bodyBits || 2.43, color: "#10b981", highlight: true },
    ];

    $("bitwidthBars").innerHTML = rows
      .map((r) => {
        const pct = Math.min(100, (r.val / 16.0) * 100);
        return `
          <div class="bw-row">
            <div class="bw-row-head">
              <span class="bw-name${r.highlight ? " highlight" : ""}">${r.name}</span>
              <span class="bw-val mono">${Number(r.val).toFixed(3)} b/w</span>
            </div>
            <div class="bw-track">
              <div class="bw-fill" style="width:${pct.toFixed(1)}%; background:${r.color};"></div>
            </div>
          </div>
        `;
      })
      .join("");

    const orderedKeys = [
      "decoder",
      "temperature",
      "top_k",
      "top_p",
      "min_p",
      "repetition_penalty",
      "seed",
      "prompt_tokens",
      "new_tokens",
      "prefill_s",
      "decode_tok_s",
      "body_read_bits_per_w",
      "all_read_bits_per_w",
      "stored_bits_per_body_w",
      "vdd_in_w",
      "j_per_tok",
      "gpu_peak_alloc_GB",
      "process_peak_rss_MB",
      "system_used_MB",
      "max_ctx",
      "load_s",
    ];
    $("statsTable").innerHTML = orderedKeys
      .filter((k) => k in stats && stats[k] !== null)
      .map(
        (k) => `
          <div class="stat-row">
            <span class="stat-k">${k}</span>
            <span class="stat-v">${stats[k] === null ? "null" : stats[k]}</span>
          </div>
        `
      )
      .join("");
  }

  function renderSparkline(points) {
    const svg = $("sparklineSvg");
    const W = 380;
    const H = 124;
    const padL = 34;
    const padR = 10;
    const padT = 14;
    const padB = 20;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxY = Math.max(28, ...points.map((p) => Math.max(p.inst, p.avg)));
    const yScale = (v) => padT + plotH - (v / maxY) * plotH;

    const ySmoke = yScale(21.16);
    const yBench = yScale(18.53);

    let gridLines = "";
    [0, 10, 20, Math.round(maxY)].forEach((tick) => {
      const y = yScale(tick);
      gridLines += `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>
        <text x="${padL - 5}" y="${y + 3}" text-anchor="end" fill="#64748b" font-size="9.5" font-family="monospace">${tick}</text>
      `;
    });

    const refLines = `
      <line x1="${padL}" y1="${ySmoke}" x2="${W - padR}" y2="${ySmoke}" stroke="rgba(16,185,129,0.45)" stroke-dasharray="4 3" stroke-width="1"/>
      <text x="${W - padR - 2}" y="${ySmoke - 3}" text-anchor="end" fill="#34d399" font-size="9" font-family="monospace">21.16 smoke</text>
      <line x1="${padL}" y1="${yBench}" x2="${W - padR}" y2="${yBench}" stroke="rgba(34,211,238,0.45)" stroke-dasharray="3 3" stroke-width="1"/>
      <text x="${W - padR - 2}" y="${yBench + 10}" text-anchor="end" fill="#22d3ee" font-size="9" font-family="monospace">18.53 KV-512</text>
    `;

    let seriesMarkup = "";
    if (points.length >= 2) {
      const xScale = (i) => padL + (i / (points.length - 1)) * plotW;
      const avgCoords = points.map((p, i) => `${xScale(i).toFixed(1)},${yScale(p.avg).toFixed(1)}`);
      const instCoords = points.map((p, i) => `${xScale(i).toFixed(1)},${yScale(p.inst).toFixed(1)}`);
      const areaPath = `M ${padL},${padT + plotH} L ${avgCoords.join(" L ")} L ${xScale(points.length - 1).toFixed(1)},${padT + plotH} Z`;
      const last = points[points.length - 1];
      seriesMarkup = `
        <defs>
          <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#10b981" stop-opacity="0.32"/>
            <stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        <path d="${areaPath}" fill="url(#sparkGrad)"/>
        <polyline points="${instCoords.join(" ")}" fill="none" stroke="rgba(34,211,238,0.42)" stroke-width="1.2"/>
        <polyline points="${avgCoords.join(" ")}" fill="none" stroke="#34d399" stroke-width="2.2" stroke-linejoin="round"/>
        <circle cx="${xScale(points.length - 1).toFixed(1)}" cy="${yScale(last.avg).toFixed(1)}" r="3.5" fill="#34d399"/>
        <text x="${padL}" y="${H - 4}" fill="#64748b" font-size="9.5" font-family="monospace">tok 1</text>
        <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="#94a3b8" font-size="9.5" font-family="monospace">tok ${points.length} • avg ${last.avg.toFixed(2)} tok/s</text>
      `;
    } else {
      seriesMarkup = `
        <text x="${(padL + W - padR) / 2}" y="${padT + plotH / 2 + 4}" text-anchor="middle" fill="#64748b" font-size="11" font-family="sans-serif">
          ${state.lang === "vi" ? "Nhấn Chạy Greedy Decode để vẽ đường tok/s trực tiếp" : "Click Run Greedy Decode to plot live tok/s"}
        </text>
      `;
    }

    svg.innerHTML = gridLines + refLines + seriesMarkup;
  }

  function renderBenchmarksTab() {
    const p = state.project;
    if (!p) return;
    const bench = p.bench || {};
    const smoke = (p.smoke && p.smoke.stats) || {};
    const tel = (p.offdevice_info && p.offdevice_info.telemetry) || {};

    $("benchHwPills").innerHTML = [
      p.hardware.short_board,
      "MAXN_SUPER 2",
      "CUDA 13.2 • sm_87",
      `${p.model}`,
      `seed ${p.seed}`,
    ]
      .map((x) => `<span class="hw-pill">${x}</span>`)
      .join("");

    const summaryCards = [
      {
        label: "Decode (KV ~512)",
        val: `${bench.tok_s || 18.53}`,
        unit: "tok/s",
        sub: `${bench.ms_per_tok || 53.97} ms/tok (IQR ${bench.ms_iqr || 0.13})`,
        cls: "kpi-emerald",
      },
      {
        label: "Smoke (128 tok)",
        val: `${smoke.decode_tok_s || 21.16}`,
        unit: "tok/s",
        sub: `${smoke.j_per_tok || 0.8027} J/tok @ ${smoke.vdd_in_w || 16.98} W`,
        cls: "kpi-emerald",
      },
      {
        label: state.lang === "vi" ? "Bit đọc Body (Đo thật)" : "Body Read (Metered)",
        val: `${(bench.body_read_bits_per_w || 2.4279).toFixed(2)}`,
        unit: "b/w",
        sub: `Stored ${p.stored_bits_per_body_weight || 4.643} b/w • 6.6× < FP16`,
        cls: "kpi-cyan",
      },
      {
        label: state.lang === "vi" ? "Năng lượng (Bench)" : "Energy (Bench)",
        val: `${bench.j_per_tok || 0.8516}`,
        unit: "J/tok",
        sub: `VDD_IN ${bench.vdd_in_w || 15.78} W (${bench.power_samples || 45} samples)`,
        cls: "kpi-amber",
      },
      {
        label: state.lang === "vi" ? "Bộ nhớ GPU / Tải" : "Peak GPU / Load",
        val: `${smoke.gpu_peak_alloc_GB || 2.29}`,
        unit: "GB",
        sub: `DRAM ${smoke.system_used_MB || 5664} MB • Load ${smoke.load_s || 37.2}s`,
        cls: "kpi-slate",
      },
    ];

    $("benchSummaryGrid").innerHTML = summaryCards
      .map(
        (c) => `
          <div class="kpi-card ${c.cls}">
            <div class="kpi-label">${c.label}</div>
            <div class="kpi-value mono">${c.val}<span class="kpi-unit">${c.unit}</span></div>
            <div class="kpi-sub mono">${c.sub}</div>
          </div>
        `
      )
      .join("");

    const tasks = (p.quality && p.quality.tasks) || [];
    const svgW = 540;
    const svgH = 228;
    const padL = 44;
    const padR = 20;
    const padT = 30;
    const padB = 40;
    const plotW = svgW - padL - padR;
    const plotH = svgH - padT - padB;
    const yS = (v) => padT + plotH - (v / 100) * plotH;

    let accSvg = "";
    [0, 20, 40, 60, 80, 100].forEach((tk) => {
      const y = yS(tk);
      accSvg += `
        <line x1="${padL}" y1="${y}" x2="${svgW - padR}" y2="${y}" stroke="rgba(148,163,184,0.13)" stroke-width="1"/>
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10.5" font-family="monospace">${tk}%</text>
      `;
    });

    accSvg += `
      <rect x="${padL}" y="7" width="11" height="11" rx="2.5" fill="#10b981"/>
      <text x="${padL + 16}" y="16" fill="#e2e8f0" font-size="11" font-family="sans-serif">DynaSlice@2.5 (mean ± SD, 3 seeds)</text>
      <rect x="${padL + 235}" y="7" width="11" height="11" rx="2.5" fill="#475569"/>
      <text x="${padL + 251}" y="16" fill="#94a3b8" font-size="11" font-family="sans-serif">Qwen2.5-3B FP16</text>
    `;

    const groupW = plotW / Math.max(tasks.length, 1);
    const barW = 54;
    tasks.forEach((tk, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const xDs = cx - barW - 6;
      const xFp = cx + 6;
      const yDs = yS(tk.dynaslice_mean);
      const yFp = yS(tk.fp16);
      const errTop = yS(tk.dynaslice_mean + tk.dynaslice_sd);
      const errBot = yS(tk.dynaslice_mean - tk.dynaslice_sd);

      accSvg += `
        <rect x="${xDs}" y="${yDs}" width="${barW}" height="${padT + plotH - yDs}" rx="5" fill="#10b981"/>
        <line x1="${xDs + barW / 2}" y1="${errTop}" x2="${xDs + barW / 2}" y2="${errBot}" stroke="#ecfdf5" stroke-width="2"/>
        <line x1="${xDs + barW / 2 - 7}" y1="${errTop}" x2="${xDs + barW / 2 + 7}" y2="${errTop}" stroke="#ecfdf5" stroke-width="2"/>
        <line x1="${xDs + barW / 2 - 7}" y1="${errBot}" x2="${xDs + barW / 2 + 7}" y2="${errBot}" stroke="#ecfdf5" stroke-width="2"/>
        <text x="${xDs + barW / 2}" y="${errTop - 6}" text-anchor="middle" fill="#34d399" font-size="11" font-weight="700" font-family="monospace">${tk.dynaslice_mean.toFixed(2)}%</text>

        <rect x="${xFp}" y="${yFp}" width="${barW}" height="${padT + plotH - yFp}" rx="5" fill="#475569"/>
        <text x="${xFp + barW / 2}" y="${yFp - 6}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600" font-family="monospace">${tk.fp16.toFixed(2)}%</text>

        <text x="${cx}" y="${svgH - 18}" text-anchor="middle" fill="#f1f5f9" font-size="12.5" font-weight="700" font-family="sans-serif">${tk.name}</text>
        <text x="${cx}" y="${svgH - 4}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="monospace">${tk.items} items • ${tk.category}</text>
      `;
    });

    $("accuracyChartWrap").innerHTML = `<svg viewBox="0 0 ${svgW} ${svgH}" style="width:100%;height:auto;display:block;">${accSvg}</svg>`;

    $("accuracyCards").innerHTML = tasks
      .map((tk) => {
        const retention = ((tk.dynaslice_mean / tk.fp16) * 100).toFixed(1);
        const delta = (tk.dynaslice_mean - tk.fp16).toFixed(2);
        return `
          <div class="acc-mini">
            <div class="acc-mini-head">
              <span class="acc-mini-title">${tk.name} (${tk.items})</span>
              <span class="acc-ret mono">${retention}% retained</span>
            </div>
            <div class="acc-mini-vals mono">
              DynaSlice: <strong>${tk.dynaslice_mean} ± ${tk.dynaslice_sd}%</strong> vs FP16 <strong>${tk.fp16}%</strong> (${delta}%)
            </div>
          </div>
        `;
      })
      .join("");

    const cmpRows = [
      ["Decode Throughput", `${bench.tok_s} tok/s (${bench.ms_per_tok} ms/tok)`, `${smoke.decode_tok_s} tok/s`],
      ["Prefill Speed / Time", `${bench.prefill_tok_by_tok_s} tok/s (token-by-token)`, `${smoke.prefill_s} s (${smoke.prompt_tokens} prompt tok)`],
      ["Whole-Board Energy (VDD_IN)", `${bench.j_per_tok} J/tok @ ${bench.vdd_in_w} W`, `${smoke.j_per_tok} J/tok @ ${smoke.vdd_in_w} W`],
      ["Body Read Bits / Weight", `${bench.body_read_bits_per_w} b/w (ref ${Number(bench.ref_metered_bits_pytorch || 2.461).toFixed(4)})`, `${smoke.body_read_bits_per_w} b/w`],
      ["All Read Bits / Weight (+FP16 Head)", `${bench.all_read_bits_per_w} b/w`, `${smoke.all_read_bits_per_w} b/w`],
      ["Stored Bits / Body Weight", `${p.stored_bits_per_body_weight} b/w`, `${smoke.stored_bits_per_body_w} b/w`],
      ["Weight Bytes / Token", `${Number(bench.weight_bytes_per_tok_MB).toFixed(1)} MB/tok`, "Dynamic per token"],
      ["EMC Bandwidth / Util", `${bench.emc_est_GBps} GB/s (${bench.emc_util_pct}% @ ${bench.emc_mhz} MHz)`, "—"],
      ["Peak GPU / Board DRAM", `${bench.gpu_mem_alloc_GB} GB alloc`, `${smoke.gpu_peak_alloc_GB} GB GPU / ${smoke.system_used_MB} MB DRAM`],
      ["Process Peak RSS / Cold Load", `KV depth ${bench.kv_depth}`, `${smoke.process_peak_rss_MB} MB RSS / ${smoke.load_s} s load`],
    ];

    $("benchComparisonTable").innerHTML = `
      <thead>
        <tr>
          <th>${state.lang === "vi" ? "Chỉ số" : "Metric"}</th>
          <th>Benchmark (KV ~512)</th>
          <th>Smoke Test (128 tok)</th>
        </tr>
      </thead>
      <tbody>
        ${cmpRows
          .map(
            (r) => `
              <tr>
                <td>${r[0]}</td>
                <td class="mono">${r[1]}</td>
                <td class="mono">${r[2]}</td>
              </tr>
            `
          )
          .join("")}
      </tbody>
    `;

    const fidTiles = [
      { label: "Greedy Prefix Agreement", val: bench.greedy_prefix_agree || "32/32", sub: "100% exact token match vs PyTorch T4 ref", color: "#34d399" },
      { label: "Teacher-Forced Argmax", val: bench.teacher_forced_argmax_agree || "33/33", sub: "100% top-1 agreement across probe sequence", color: "#34d399" },
      { label: "Depth-Sum Mismatch", val: `${bench.depth_sum_mismatch ?? 0} / ${(bench.depth_sum_total || 123620).toLocaleString()}`, sub: "Bit-exact dynamic channel-depth selection", color: "#22d3ee" },
      { label: "Kernel Check Max Rel Err", val: `${bench.kernel_check_max_rel_err || 0.00068}`, sub: "Custom CUDA gemv_cm_k vs PyTorch reference", color: "#22d3ee" },
      { label: "Logit Mean / Max Abs Diff", val: `${bench.logit_mean_abs_diff} / ${bench.logit_max_abs_diff}`, sub: `PyTorch-vs-PyTorch floor: ${bench.pt_floor_logit_mean_abs_diff} / ${bench.pt_floor_logit_max_abs_diff}`, color: "#fbbf24" },
      { label: "Logit Ref Absmax", val: `${bench.logit_ref_absmax || 32.34}`, sub: `Status: ${(bench.status || "ok").toUpperCase()} • seed ${bench.seed ?? 0}`, color: "#cbd5e1" },
    ];

    $("fidelityGrid").innerHTML = fidTiles
      .map(
        (f) => `
          <div class="metric-tile">
            <div class="metric-tile-label">${f.label}</div>
            <div class="metric-tile-val mono" style="color:${f.color}">${f.val}</div>
            <div class="metric-tile-sub">${f.sub}</div>
          </div>
        `
      )
      .join("");

    const quantTiles = [
      { label: "Empirical Dynamic Gain", val: `+${Number(tel.emp_dyn_gain_db || 8.3649).toFixed(2)} dB`, sub: "Dynamic bit allocation SNR improvement", color: "#34d399" },
      { label: "Coding Gain (G)", val: `${Number(tel.coding_gain_G || 1.1315).toFixed(4)}`, sub: "Equalization + bit-plane coding efficiency", color: "#22d3ee" },
      { label: "Top-5% Activation Energy Share", val: `${(Number(tel.top5_energy_share || 0.6026) * 100).toFixed(2)}%`, sub: `W4 top-5% tail share: ${(Number(tel.w4_top5_tail_share || 0.4043) * 100).toFixed(2)}%`, color: "#fbbf24" },
      { label: "Heavy-Tail Fraction (n_heavy)", val: `${(Number(tel.heavy_tail_actual_frac || 0.2508) * 100).toFixed(2)}%`, sub: "Eligible for 6-bit residual plane W_r2", color: "#fbbf24" },
      { label: "Calibration Depth-6 Fraction", val: `${(Number(tel.frac_k6_calib || 0.0803) * 100).toFixed(2)}%`, sub: "Avg channels dynamically routed to 6-bit", color: "#cbd5e1" },
      { label: "LUT Refit MSE Gain", val: `+${Number(tel.lut_refit_mse_gain_pct || 1.2042).toFixed(2)}%`, sub: `Quant time ${p.offdevice_info.quant_time_s || 659.6}s on ${p.quantized_on}`, color: "#34d399" },
    ];

    $("quantTelemetryGrid").innerHTML = quantTiles
      .map(
        (q) => `
          <div class="metric-tile">
            <div class="metric-tile-label">${q.label}</div>
            <div class="metric-tile-val mono" style="color:${q.color}">${q.val}</div>
            <div class="metric-tile-sub">${q.sub}</div>
          </div>
        `
      )
      .join("");
  }

  function sampleActivationGroup(seed, outlierPct) {
    let s = (seed * 2654435761) >>> 0;
    const rand = () => {
      s = (1664525 * s + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const alpha = 0.8 + (outlierPct / 100) * 2.2;
    const arr = [];
    for (let j = 0; j < 128; j++) {
      const isHeavy = j < 32;
      const u = Math.max(0.002, rand());
      let score;
      if (isHeavy) {
        const rankBoost = Math.pow(1 - j / 36, alpha) * (1.8 + outlierPct / 28);
        score = 0.32 + rankBoost * (0.45 + 0.9 * rand()) + Math.pow(-Math.log(u), 0.7) * 0.22;
      } else {
        score = Math.pow(rand(), 1.45) * (0.85 - (j - 32) / 260) + 0.03;
      }
      arr.push({ j, isHeavy, score: Math.max(0.02, score), depth: 0 });
    }
    return arr;
  }

  function allocateDepths(channels, targetBudget) {
    const maxScore = Math.max(...channels.map((c) => c.score), 1e-4);
    const evalWithScale = (scale) => {
      const th2 = 0.14 * scale;
      const th4 = 0.42 * scale;
      const th6 = 0.92 * scale;
      let sum = 0;
      for (const c of channels) {
        let d = 0;
        if (c.score >= th6 && c.isHeavy) d = 6;
        else if (c.score >= th4) d = 4;
        else if (c.score >= th2) d = 2;
        sum += d;
      }
      return sum / channels.length;
    };

    let lo = 0.01;
    let hi = maxScore * 6.0;
    for (let iter = 0; iter < 28; iter++) {
      const mid = (lo + hi) / 2;
      if (evalWithScale(mid) > targetBudget) lo = mid;
      else hi = mid;
    }
    const scale = (lo + hi) / 2;
    const th2 = 0.14 * scale;
    const th4 = 0.42 * scale;
    const th6 = 0.92 * scale;

    for (const c of channels) {
      if (c.score >= th6 && c.isHeavy) c.depth = 6;
      else if (c.score >= th4) c.depth = 4;
      else if (c.score >= th2) c.depth = 2;
      else c.depth = 0;
    }
    return { th2, th4, th6 };
  }

  function initVisualizer() {
    stepVisualizer(false);
  }

  function stepVisualizer(incrementToken = true) {
    if (incrementToken) state.vizTokenIdx += 1;
    const budget = parseFloat($("vizBudgetSlider").value);
    const outlier = parseInt($("vizOutlierSlider").value, 10);
    $("vizBudgetVal").textContent = `${budget.toFixed(2)} b/w`;
    $("vizOutlierVal").textContent = `${outlier}%`;

    state.vizChannels = sampleActivationGroup(state.vizTokenIdx * 17 + outlier, outlier);
    const thresholds = allocateDepths(state.vizChannels, budget);
    renderChannelSimSvg(state.vizChannels, thresholds);
    renderVisualizerMetrics();
  }

  function recomputeVisualizerBudgetOnly() {
    const budget = parseFloat($("vizBudgetSlider").value);
    $("vizBudgetVal").textContent = `${budget.toFixed(2)} b/w`;
    if (!state.vizChannels.length) {
      stepVisualizer(false);
      return;
    }
    const thresholds = allocateDepths(state.vizChannels, budget);
    renderChannelSimSvg(state.vizChannels, thresholds);
    renderVisualizerMetrics();
  }

  function renderChannelSimSvg(channels, thresholds) {
    const svg = $("channelSimSvg");
    const W = 960;
    const H = 220;
    const padL = 38;
    const padR = 14;
    const padT = 18;
    const padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxScore = Math.max(...channels.map((c) => c.score), thresholds.th6 * 1.15, 1.5);
    const yS = (v) => padT + plotH - Math.min(1, v / maxScore) * plotH;
    const colW = plotW / 128;
    const depthColor = { 0: "#334155", 2: "#22d3ee", 4: "#10b981", 6: "#f59e0b" };
    const heavyX = padL + 32 * colW;

    let markup = `
      <rect x="${padL}" y="${padT}" width="${32 * colW}" height="${plotH}" fill="rgba(245,158,11,0.06)"/>
      <line x1="${heavyX}" y1="${padT}" x2="${heavyX}" y2="${padT + plotH}" stroke="rgba(245,158,11,0.55)" stroke-dasharray="4 3" stroke-width="1.2"/>
    `;

    [
      { val: thresholds.th2, col: "rgba(34,211,238,0.45)", label: "th₂ (2b)" },
      { val: thresholds.th4, col: "rgba(16,185,129,0.5)", label: "th₄ (4b)" },
      { val: thresholds.th6, col: "rgba(245,158,11,0.55)", label: "th₆ (6b heavy)" },
    ].forEach((th) => {
      if (th.val <= maxScore) {
        const y = yS(th.val);
        markup += `
          <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${th.col}" stroke-dasharray="3 3" stroke-width="1"/>
          <text x="${W - padR - 2}" y="${Math.max(padT + 9, y - 3)}" text-anchor="end" fill="${th.col}" font-size="9.5" font-family="monospace">${th.label}</text>
        `;
      }
    });

    channels.forEach((c, idx) => {
      const x = padL + idx * colW + 1;
      const y = yS(c.score);
      const h = Math.max(3, padT + plotH - y);
      markup += `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, colW - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="${depthColor[c.depth]}" opacity="${c.depth === 0 ? "0.55" : "0.95"}">
          <title>ch[${c.j}] (${c.isHeavy ? "heavy-tail" : "standard"}) | score=${c.score.toFixed(2)} | depth=${c.depth}-bit</title>
        </rect>
      `;
    });

    markup += `
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.28)" stroke-width="1"/>
      <text x="${padL}" y="${H - 7}" fill="#64748b" font-size="10" font-family="monospace">j=0</text>
      <text x="${heavyX}" y="${H - 7}" text-anchor="middle" fill="#fbbf24" font-size="10" font-family="monospace">n_heavy=32</text>
      <text x="${padL + 64 * colW}" y="${H - 7}" text-anchor="middle" fill="#64748b" font-size="10" font-family="monospace">j=64</text>
      <text x="${W - padR}" y="${H - 7}" text-anchor="end" fill="#64748b" font-size="10" font-family="monospace">j=127 (token #${state.vizTokenIdx})</text>
      <text x="12" y="${padT + plotH / 2}" transform="rotate(-90 12 ${padT + plotH / 2})" text-anchor="middle" fill="#64748b" font-size="10" font-family="monospace">|x_eq| · γ</text>
    `;

    svg.innerHTML = markup;
  }

  function renderVisualizerMetrics() {
    if (!state.vizChannels.length) return;
    const counts = { 0: 0, 2: 0, 4: 0, 6: 0 };
    let bitSum = 0;
    for (const c of state.vizChannels) {
      counts[c.depth] += 1;
      bitSum += c.depth;
    }
    const active = 128 - counts[0];
    const avgBits = bitSum / 128;
    const savedFp16 = ((1 - avgBits / 16) * 100).toFixed(1);
    const savedW4 = ((1 - avgBits / 4) * 100).toFixed(1);

    const cards = [
      { label: state.lang === "vi" ? "Bit đọc trung bình" : "Effective Read Bits", val: `${avgBits.toFixed(2)} b/w`, sub: `cnt[g] = ${active} / 128 active`, cls: "kpi-emerald" },
      { label: state.lang === "vi" ? "Tiết kiệm băng thông" : "Bandwidth Reduction", val: `-${savedFp16}%`, sub: `vs FP16 (${Number(savedW4) >= 0 ? `-${savedW4}%` : `+${Math.abs(Number(savedW4))}%`} vs W4)`, cls: "kpi-cyan" },
      { label: "0-bit (Skipped)", val: `${counts[0]} ch`, sub: `${((counts[0] / 128) * 100).toFixed(1)}% compacted out`, cls: "kpi-slate" },
      { label: "2-bit / 4-bit Planes", val: `${counts[2]} / ${counts[4]}`, sub: `W_s2 (${counts[2]}) • +b2,b3 (${counts[4]})`, cls: "kpi-cyan" },
      { label: "6-bit Heavy-Tail (W_r2)", val: `${counts[6]} ch`, sub: `${((counts[6] / 128) * 100).toFixed(1)}% (calib ref: 8.03%)`, cls: "kpi-amber" },
    ];

    $("vizMetricsRow").innerHTML = cards
      .map(
        (c) => `
          <div class="kpi-card ${c.cls}">
            <div class="kpi-label">${c.label}</div>
            <div class="kpi-value mono" style="font-size:19px;">${c.val}</div>
            <div class="kpi-sub mono">${c.sub}</div>
          </div>
        `
      )
      .join("");
  }

  function toggleVizAutoPlay(forceState) {
    const btn = $("vizAutoBtn");
    const shouldRun = forceState !== undefined ? forceState : !state.vizAutoTimer;
    if (shouldRun) {
      if (state.vizAutoTimer) clearInterval(state.vizAutoTimer);
      state.vizAutoTimer = setInterval(() => stepVisualizer(true), 650);
      btn.textContent = t("viz.pausePlay");
    } else {
      if (state.vizAutoTimer) clearInterval(state.vizAutoTimer);
      state.vizAutoTimer = null;
      btn.textContent = t("viz.autoPlay");
    }
  }

  function renderPipelineDiagram() {
    const wrap = $("pipelineDiagram");
    wrap.innerHTML = PIPELINE_STAGES.map(
      (s, i) => `
        <button type="button" class="pipe-node${state.selectedPipeStage === s.id ? " active" : ""}" data-stage="${s.id}">
          <div class="pipe-node-tag mono">${s.tag}</div>
          <div class="pipe-node-title mono">${s.title}</div>
          <div class="pipe-node-sub">${s.sub}</div>
        </button>
        ${i < PIPELINE_STAGES.length - 1 ? '<span class="pipe-arrow" aria-hidden="true">→</span>' : ""}
      `
    ).join("");

    wrap.querySelectorAll(".pipe-node").forEach((node) => {
      node.addEventListener("click", () => {
        state.selectedPipeStage = node.dataset.stage;
        renderPipelineDiagram();
        renderPipelineDetail();
      });
    });
    renderPipelineDetail();
  }

  function renderPipelineDetail() {
    const stage = PIPELINE_STAGES.find((s) => s.id === state.selectedPipeStage) || PIPELINE_STAGES[0];
    const desc = state.lang === "vi" ? stage.detail_vi : stage.detail_en;
    $("pipelineDetail").innerHTML = `
      <h4><span class="mini-badge mono">${stage.tag}</span> <span class="mono">${stage.title}</span> — ${stage.sub}</h4>
      <div>${desc}</div>
    `;
  }

  function renderDeployTab() {
    if (!state.status || !state.project) return;
    const d = state.status.diagnostics || {};
    const p = state.project;

    const diagRows = [
      {
        label: state.lang === "vi" ? "Chế độ chạy hiện tại" : "Active Runtime Mode",
        val:
          state.status.mode === "live"
            ? `<span class="badge-ok mono">LIVE JETSON CUDA</span>`
            : `<span class="badge-warn mono">SIMULATION / REPLAY</span>`,
      },
      {
        label: "Host OS / Architecture",
        val: `<span class="mono">${escapeHtml(d.host_os || "—")} (${escapeHtml(d.host_arch || "—")})</span>`,
      },
      {
        label: "Python / PyTorch / CUDA",
        val: d.cuda_available
          ? `<span class="badge-ok mono">Python ${d.python_version} • Torch ${d.torch_version} • ${escapeHtml(d.gpu_name || "CUDA")}</span>`
          : `<span class="badge-warn mono">Python ${d.python_version} • ${d.torch_available ? `Torch ${d.torch_version} (no CUDA)` : "PyTorch not installed"}</span>`,
      },
      {
        label: "Transformers Library",
        val: d.transformers_available
          ? `<span class="badge-ok mono">INSTALLED</span>`
          : `<span class="badge-warn mono">NOT INSTALLED</span>`,
      },
      {
        label: "Engine / Weights Dir",
        val: `<span class="mono" style="font-size:11px;">${escapeHtml(state.status.weights_dir || "")}</span>`,
      },
      {
        label: state.lang === "vi" ? "Tệp bắt buộc cho Live CUDA" : "Required Live Files",
        val:
          d.missing_files && d.missing_files.length
            ? `<span class="badge-miss mono">Missing: ${escapeHtml(d.missing_files.join(", "))}</span>`
            : `<span class="badge-ok mono">ALL PRESENT (7/7)</span>`,
      },
    ];

    $("envDiagList").innerHTML = diagRows
      .map(
        (r) => `
          <div class="diag-row">
            <span class="diag-label">${r.label}</span>
            <span class="diag-val">${r.val}</span>
          </div>
        `
      )
      .join("");

    $("manifestMetaSub").textContent = `engine_commit: ${(p.engine_commit || "").slice(0, 12)} • calib_hash: ${p.calib_hash} • code_hash: ${p.code_hash} • ${p.calibration}`;

    const files = p.files || [];
    $("manifestTable").innerHTML = `
      <thead>
        <tr>
          <th>File</th>
          <th>${state.lang === "vi" ? "Trạng thái trên máy này" : "Local Disk Status"}</th>
          <th>${state.lang === "vi" ? "Vị trí / Kích thước" : "Path / Size"}</th>
          <th>SHA-256 (bundle_manifest.json)</th>
        </tr>
      </thead>
      <tbody>
        ${files
          .map(
            (f) => `
              <tr>
                <td class="mono"><strong>${escapeHtml(f.name)}</strong></td>
                <td>
                  ${
                    f.present
                      ? `<span class="badge-ok mono">${state.lang === "vi" ? "CÓ SẴN" : "PRESENT"}</span>`
                      : `<span class="badge-miss mono">${state.lang === "vi" ? "CHƯA CÓ TRÊN MÁY" : "NEED WEIGHTS"}</span>`
                  }
                </td>
                <td class="mono">${f.location ? `${escapeHtml(f.location)} (${formatBytes(f.size_bytes)})` : "—"}</td>
                <td class="mono sha-cell">${escapeHtml(f.sha256)}</td>
              </tr>
            `
          )
          .join("")}
      </tbody>
    `;
  }

  function bindEvents() {
    qsa(".nav-tab").forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.tab))
    );
    $("modeBadge").addEventListener("click", () => switchTab("deploy"));
    qsa(".lang-btn").forEach((btn) =>
      btn.addEventListener("click", () => applyLanguage(btn.dataset.lang))
    );

    qsa("#templatePills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.templateMode = btn.dataset.template;
        qsa("#templatePills .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("stopStringsInput").value = defaultStopsForMode(state.templateMode);
        updatePromptPreview();
      });
    });

    $("promptInput").addEventListener("input", () => {
      state.activePresetId = null;
      renderPresets();
      updatePromptPreview();
    });

    $("promptInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runGeneration();
      }
    });

    qsa("#decoderPills .dec-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.decoder = btn.dataset.decoder;
        // Set helpful default repetition penalty when switching between greedy and sampling
        if (state.decoder === "greedy") {
          $("repPenaltyRange").value = "1.00";
        } else if ($("repPenaltyRange").value === "1.00") {
          $("repPenaltyRange").value = "1.10";
        }
        renderDecoderUI();
      });
    });

    ["tempRange", "topPRange", "topKRange", "minPRange", "repPenaltyRange", "seedInput"].forEach((id) => {
      $(id).addEventListener("input", renderDecoderUI);
    });

    $("maxTokensRange").addEventListener("input", (e) => {
      $("maxTokensVal").textContent = e.target.value;
    });

    $("runBtn").addEventListener("click", runGeneration);
    $("stopBtn").addEventListener("click", stopGeneration);
    $("loadModelBtn").addEventListener("click", preloadEngine);
    $("clearBtn").addEventListener("click", () => {
      $("promptInput").value = "";
      state.activePresetId = null;
      renderPresets();
      updatePromptPreview();
      $("outputGenerated").textContent = "";
      $("outputPromptEcho").textContent = "";
      $("outputContent").classList.add("hidden");
      $("outputPlaceholder").classList.remove("hidden");
      $("verifiedReplayBadge").classList.add("hidden");
      setPhase("idle", "IDLE");
      updateContextBar(0, 0);
      renderSparkline([]);
    });

    $("copyOutputBtn").addEventListener("click", () => {
      if (!state.lastOutputText) return;
      navigator.clipboard?.writeText(state.lastOutputText);
      showToast(state.lang === "vi" ? "Đã sao chép văn bản đầu ra" : "Copied generated text");
    });

    $("copyStatsBtn").addEventListener("click", () => {
      if (!state.lastStats) return;
      navigator.clipboard?.writeText(JSON.stringify(state.lastStats, null, 2));
      showToast(state.lang === "vi" ? "Đã sao chép JSON thông số" : "Copied stats JSON");
    });

    qsa(".copy-cmd-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = $(btn.dataset.cmd);
        if (el) {
          navigator.clipboard?.writeText(el.textContent);
          showToast(state.lang === "vi" ? "Đã sao chép lệnh khởi chạy" : "Copied command");
        }
      });
    });

    $("vizBudgetSlider").addEventListener("input", recomputeVisualizerBudgetOnly);
    $("vizOutlierSlider").addEventListener("input", () => stepVisualizer(false));
    $("vizNextTokBtn").addEventListener("click", () => stepVisualizer(true));
    $("vizAutoBtn").addEventListener("click", () => toggleVizAutoPlay());
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadInitialData();
  });
})();
