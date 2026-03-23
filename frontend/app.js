/**
 * app.js — Web Audio API + WebSocket 二进制流处理
 *
 * 职责：
 * - 获取麦克风权限，捕获 PCM 音频流
 * - 通过 WebSocket 将音频发送至后端
 * - 接收后端返回的 STT 转录文本（JSON）
 * - 接收后端返回的 TTS 音频字节（binary），实时播放
 * - 处理打断信号，立即停止当前音频播放
 */

// ─────────────────────────────────────────────────────────────────────────────
// 状态管理
// ─────────────────────────────────────────────────────────────────────────────

const state = {
  ws: null,
  audioContext: null,
  mediaStream: null,
  workletNode: null,
  isRecording: false,
  isAgentSpeaking: false,
  clientId: `client_${Date.now()}`,

  // TTS 播放队列
  audioQueue: [],
  isPlayingAudio: false,
  currentSource: null,
  roleModeEnabled: false,
  generationModeEnabled: false,

  // UI 元素缓存
  ui: {},
};

const ASSET_VERSION = "20260323-no-timer-stt-reconnect";

// ─────────────────────────────────────────────────────────────────────────────
// WebSocket 连接
// ─────────────────────────────────────────────────────────────────────────────

function connectWebSocket() {
  const wsUrl = `ws://${window.location.host}/ws/${state.clientId}`;
  log(`正在连接 WebSocket: ${wsUrl}`, "info");

  state.ws = new WebSocket(wsUrl);
  state.ws.binaryType = "arraybuffer";

  state.ws.onopen = () => {
    log("✅ WebSocket 连接成功", "success");
    updateStatus("已连接，点击「开始录音」参与辩论");
    state.ui.startBtn.disabled = false;
    syncDebateConfig();
    syncGenerationMode();

    // 移除“等待 WebSocket 连接...”提示
    if (state.ui.transcriptContainer) {
      const span = state.ui.transcriptContainer.querySelector("span");
      if (span && span.textContent.includes("等待 WebSocket 连接")) {
        span.textContent = "已连接，等待对方发言...";
        span.style.color = "#5dbc7c";
      }
    }
  };

  state.ws.onclose = (e) => {
    log(`WebSocket 断开 (code: ${e.code})`, "warning");
    updateStatus("连接断开，正在重连...");
    setTimeout(connectWebSocket, 2000);
  };

  state.ws.onerror = (e) => {
    log(`WebSocket 错误: ${JSON.stringify(e)}`, "error");
  };

  state.ws.onmessage = (event) => {
    if (event.data instanceof ArrayBuffer) {
      // 二进制数据 = TTS 音频字节
      handleAudioChunk(event.data);
    } else {
      // 文本数据 = 控制消息 JSON
      try {
        const msg = JSON.parse(event.data);
        handleControlMessage(msg);
      } catch (e) {
        console.warn("无法解析消息:", event.data);
      }
    }
  };
}

function applyRoleModeUI() {
  const stageGroup = state.ui.stageSelectGroup;
  const group = state.ui.roleSelectGroup;
  const hint = state.ui.roleModeHint;
  if (stageGroup) {
    stageGroup.style.display = state.roleModeEnabled ? "block" : "none";
  }
  if (group) {
    group.style.display = state.roleModeEnabled ? "block" : "none";
  }
  if (state.ui.stageSelect) {
    state.ui.stageSelect.disabled = !state.roleModeEnabled;
  }
  if (state.ui.roleSelect) {
    state.ui.roleSelect.disabled = !state.roleModeEnabled;
  }
  if (hint) {
    hint.textContent = state.roleModeEnabled
      ? "当前启用正式辩论设定：会注入辩论环节与一辩到四辩信息。"
      : "当前关闭正式辩论设定：只按正反方交锋，不注入第几辩与正式环节。";
  }
}

function applyGenerationModeUI() {
  const hint = state.ui.generationModeHint;
  if (hint) {
    hint.textContent = state.generationModeEnabled
      ? "当前为正式 generation：使用 full prompt、full context 与完整辩论方法论。"
      : "当前为测试 generation：使用 fast generation，优先验证功能链路与交互正确性。";
  }
}

function syncDebateConfig() {
  sendControlMessage({ type: "set_role_mode", enabled: state.roleModeEnabled });
  if (state.roleModeEnabled && state.ui.stageSelect) {
    sendControlMessage({ type: "set_stage", stage: state.ui.stageSelect.value });
  }
  if (state.roleModeEnabled && state.ui.roleSelect) {
    sendControlMessage({ type: "set_role", role: state.ui.roleSelect.value });
  }
}

function syncGenerationMode() {
  sendControlMessage({ type: "set_generation_mode", enabled: state.generationModeEnabled });
}

// ─────────────────────────────────────────────────────────────────────────────
// 控制消息处理
// ─────────────────────────────────────────────────────────────────────────────

function handleControlMessage(msg) {
  switch (msg.type) {
    case "transcript":
      displayTranscript(msg.text, msg.is_final, msg.speech_final);
      break;

    case "agent_transcript":
      displayAgentTranscript(msg.text);
      break;

    case "agent_evaluating":
      updateAgentStatus("evaluating");
      break;

    case "agent_judged": {
      const confidence = typeof msg.confidence === "number"
        ? msg.confidence.toFixed(2)
        : "--";
      log(
        `🧭 Judge: identity=${msg.speaker_identity}, stance=${msg.stance_alignment}, target=${msg.address_target}, speak=${msg.speak}, reason=${msg.reason_tag}, conf=${confidence}`,
        "info"
      );
      updateStatus(
        `Judge: ${msg.speaker_identity} / ${msg.reason_tag} / speak=${msg.speak}`
      );
      break;
    }

    case "agent_notice":
      log(`Agent ${msg.source}: ${msg.message}`, msg.level || "warning");
      updateStatus(`Agent ${msg.source}: ${msg.message}`);
      break;

    case "agent_skipped":
      log("⏭️ Agent 判断无需发言，继续旁听。", "info");
      updateAgentStatus("idle");
      break;

    case "agent_thinking":
      log(`🤔 Agent 正在分析: "${msg.transcript.slice(0, 30)}..."`, "info");
      updateAgentStatus("thinking");
      break;

    case "agent_done":
      log("✅ Agent 发言结束", "success");
      updateAgentStatus("idle");
      state.isAgentSpeaking = false;
      const c = state.ui.transcriptContainer;
      if (c) {
        const lastChild = c.lastElementChild;
        if (lastChild && lastChild.classList.contains("transcript-agent")) {
          lastChild.classList.add("final");
        }
      }
      break;

    case "interrupt":
      log("⚡ 收到打断信号，停止当前播放", "warning");
      stopCurrentAudio();
      break;

    case "error":
      log(`❌ 服务器错误: ${msg.message}`, "error");
      break;

    case "memory_export":
      displayMemoryExport(msg.content);
      break;

    case "pong":
      // 心跳响应，静默处理
      break;

    default:
      console.log("未知消息类型:", msg);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 麦克风音频捕获
// ─────────────────────────────────────────────────────────────────────────────

async function startRecording() {
  try {
    // 请求麦克风权限
    state.mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: 16000,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    // 创建 AudioContext
    state.audioContext = new AudioContext({ sampleRate: 16000 });

    // 使用 AudioWorklet 捕获 PCM 数据（低延迟）
    await state.audioContext.audioWorklet.addModule(
      `/static/audio-processor.js?v=${ASSET_VERSION}`
    );

    const sourceNode = state.audioContext.createMediaStreamSource(
      state.mediaStream
    );
    state.workletNode = new AudioWorkletNode(
      state.audioContext,
      "pcm-processor"
    );

    // 接收 Worklet 捕获的 PCM 数据并发送至 WebSocket
    state.workletNode.port.onmessage = (event) => {
      if (state.ws?.readyState === WebSocket.OPEN && state.isRecording) {
        // 将 Float32Array 转换为 Int16Array（LINEAR16 格式）
        const float32 = event.data;
        const int16 = convertFloat32ToInt16(float32);
        state.ws.send(int16.buffer);
      }
    };

    sourceNode.connect(state.workletNode);
    // 注意：workletNode 不需要连接到 destination（我们不播放麦克风输入）

    state.isRecording = true;
    log("🎙️ 录音开始，正在监听...", "success");
    updateStatus("正在录音，对方发言后 Agent 将自动驳论");
    state.ui.startBtn.textContent = "⏹ 停止录音";
    state.ui.startBtn.onclick = stopRecording;

  } catch (err) {
    log(`麦克风访问失败: ${err.message}`, "error");
    alert("无法访问麦克风，请检查权限设置");
  }
}

function stopRecording() {
  state.isRecording = false;

  if (state.workletNode) {
    state.workletNode.disconnect();
    state.workletNode = null;
  }

  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((track) => track.stop());
    state.mediaStream = null;
  }

  if (state.audioContext) {
    state.audioContext.close();
    state.audioContext = null;
  }

  log("⏹ 录音已停止", "info");
  updateStatus("录音已停止，点击「开始录音」继续");
  state.ui.startBtn.textContent = "🎙 开始录音";
  state.ui.startBtn.onclick = startRecording;
}

// ─────────────────────────────────────────────────────────────────────────────
// TTS 音频播放（流式队列）
// ─────────────────────────────────────────────────────────────────────────────

// 为了避免重叠播放，我们建立一个待定二进制块列表。
// 每次收到音频数据，放入待定区。并触发尝试播放。
let pendingAudioChunks = [];

function handleAudioChunk(arrayBuffer) {
  state.isAgentSpeaking = true;
  updateAgentStatus("speaking");

  pendingAudioChunks.push(new Uint8Array(arrayBuffer));
  processAudioQueue();
}

async function processAudioQueue() {
  // 已经在播放中，或没有待处理的音频
  if (state.isPlayingAudio || pendingAudioChunks.length === 0) return;

  state.isPlayingAudio = true;

  // 取出所有当前的待定数据，合并成一个完整的 Uint8Array 来解码
  // 注意：流式 TTS MP3 块由于往往切在帧中间，单独解码会失败或产生杂音，
  // 我们将当前累积的块合起来。如果你想实现极低延迟，建议依赖 MediaSource Ext (MSE)
  // 或保证后端返回的是完整的 WAV PCM 格式。
  // 在这里为了解决重叠播放，我们先合并当前收到的缓冲并解码。
  let totalLength = 0;
  for (const chunk of pendingAudioChunks) {
    totalLength += chunk.length;
  }
  const combinedBuffer = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of pendingAudioChunks) {
    combinedBuffer.set(chunk, offset);
    offset += chunk.length;
  }
  pendingAudioChunks = []; // 清空待定队列

  try {
    if (!state.playbackContext) {
      state.playbackContext = new AudioContext();
    }

    // 恢复被暂停的上下文
    if (state.playbackContext.state === 'suspended') {
      await state.playbackContext.resume();
    }

    const audioBuffer = await state.playbackContext.decodeAudioData(combinedBuffer.buffer.slice(0));

    const source = state.playbackContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(state.playbackContext.destination);
    state.currentSource = source;
    source.start();

    source.onended = () => {
      state.currentSource = null;
      state.isPlayingAudio = false;
      // 检查看是否有新加入的流，如果有继续播放
      if (pendingAudioChunks.length > 0) {
        processAudioQueue();
      } else if (!state.isAgentSpeaking) {
        updateAgentStatus("idle");
      }
    };
  } catch (e) {
    console.debug("音频解码跳过（片段可能不完整）:", e.message);
    state.isPlayingAudio = false;
    // 继续尝试处理下一个累积队列
    if (pendingAudioChunks.length > 0) {
      processAudioQueue();
    }
  }
}

function stopCurrentAudio() {
  if (state.currentSource) {
    try {
      state.currentSource.stop();
    } catch (e) {
      // 已停止则忽略
    }
    state.currentSource = null;
  }
  pendingAudioChunks = []; // 清空缓冲
  state.isPlayingAudio = false;
  state.isAgentSpeaking = false;
  updateAgentStatus("idle");
}

// ─────────────────────────────────────────────────────────────────────────────
// 工具函数
// ─────────────────────────────────────────────────────────────────────────────

function convertFloat32ToInt16(float32Array) {
  const int16Array = new Int16Array(float32Array.length);
  for (let i = 0; i < float32Array.length; i++) {
    const clamped = Math.max(-1, Math.min(1, float32Array[i]));
    int16Array[i] = clamped * 32767;
  }
  return int16Array;
}

function sendControlMessage(data) {
  if (state.ws?.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(data));
    return true;
  }
  log("WebSocket 尚未连接，控制消息未发送。", "warning");
  return false;
}

// ─────────────────────────────────────────────────────────────────────────────
// UI 更新
// ─────────────────────────────────────────────────────────────────────────────

function displayTranscript(text, isFinal, speechFinal) {
  const container = state.ui.transcriptContainer;
  if (!container) return;

  if (speechFinal) {
    // 最终结果：添加新行
    const p = document.createElement("p");
    p.className = "transcript-final";
    p.textContent = `🗣 ${text}`;
    container.appendChild(p);
    container.scrollTop = container.scrollHeight;
  } else if (!isFinal) {
    // 中间结果：更新最后一行
    let interim = container.querySelector(".transcript-interim");
    if (!interim) {
      interim = document.createElement("p");
      interim.className = "transcript-interim";
      container.appendChild(interim);
    }
    interim.textContent = `💬 ${text}`;
  }
}

function displayAgentTranscript(text) {
  const container = state.ui.transcriptContainer;
  if (!container) return;

  let agentParagraph = container.lastElementChild;
  if (!agentParagraph || !agentParagraph.classList.contains("transcript-agent") || agentParagraph.classList.contains("final")) {
    agentParagraph = document.createElement("p");
    agentParagraph.className = "transcript-agent";
    agentParagraph.style.cssText = "font-size: 1.05rem; line-height: 1.7; padding: 0.75rem 1rem; background: rgba(192, 57, 43, 0.05); border-left: 3px solid var(--accent); border-radius: 0 4px 4px 0; margin-top: 1rem;";
    agentParagraph.textContent = "🤖 ";
    container.appendChild(agentParagraph);
  }
  agentParagraph.textContent += text;
  container.scrollTop = container.scrollHeight;
}

function submitManualTurn() {
  const input = state.ui.manualTurnInput;
  if (!input) return;

  const text = input.value.trim();
  if (!text) {
    log("手动输入为空，未发送。", "warning");
    return;
  }

  const sent = sendControlMessage({
    type: "manual_turn",
    text,
  });
  if (!sent) return;

  log(`⌨️ 手动发送完整话轮: "${text.slice(0, 40)}${text.length > 40 ? "..." : ""}"`, "info");
  updateStatus("手动话轮已提交，Agent 正在 Judge...");
  input.value = "";
}

function log(message, level = "info") {
  console.log(`[${level.toUpperCase()}] ${message}`);
  const logEl = state.ui.logContainer;
  if (!logEl) return;

  const entry = document.createElement("div");
  entry.className = `log-entry log-${level}`;
  entry.textContent = `${new Date().toLocaleTimeString()} ${message}`;
  logEl.appendChild(entry);
  logEl.scrollTop = logEl.scrollHeight;

  // 保留最近 50 条日志
  while (logEl.children.length > 50) {
    logEl.removeChild(logEl.firstChild);
  }
}

function updateStatus(text) {
  if (state.ui.statusText) {
    state.ui.statusText.textContent = text;
  }
}

function updateAgentStatus(status) {
  const el = state.ui.agentStatus;
  if (!el) return;
  const statusMap = {
    idle: { text: "待命中", cls: "status-idle" },
    evaluating: { text: "判断语境中...", cls: "status-thinking" },
    thinking: { text: "构思反驳中...", cls: "status-thinking" },
    speaking: { text: "正在发言", cls: "status-speaking" },
  };
  const s = statusMap[status] || statusMap.idle;
  el.textContent = s.text;
  el.className = `agent-status ${s.cls}`;
}

function displayMemoryExport(markdown) {
  const modal = document.getElementById("memoryModal");
  const content = document.getElementById("memoryContent");
  if (modal && content) {
    content.textContent = markdown;
    modal.style.display = "flex";
  }
}

function openModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) {
    modal.style.display = "flex";
  }
}

function closeModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) {
    modal.style.display = "none";
  }
}

function renderJudgeRubricSection(title, items) {
  const block = document.createElement("section");
  block.className = "rubric-block";

  const header = document.createElement("div");
  header.className = "rubric-title";
  header.textContent = title;
  block.appendChild(header);

  const list = document.createElement("ol");
  list.className = "rubric-list";

  items.forEach((item) => {
    const li = document.createElement("li");
    if (typeof item === "string") {
      li.textContent = item;
    } else {
      const rule = document.createElement("div");
      rule.textContent = item.rule || "";
      li.appendChild(rule);

      if (item.note) {
        const note = document.createElement("div");
        note.className = "rubric-note";
        note.textContent = item.note;
        li.appendChild(note);
      }
    }
    list.appendChild(li);
  });

  block.appendChild(list);
  return block;
}

async function loadJudgeRubric() {
  try {
    const response = await fetch("/api/judge-rubric");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const rubric = await response.json();

    const container = state.ui.judgeRubricContent;
    if (!container) return;
    container.innerHTML = "";

    const summary = document.createElement("div");
    summary.className = "rubric-summary";
    summary.textContent = rubric.summary || "暂无规则说明";
    container.appendChild(summary);

    container.appendChild(renderJudgeRubricSection("强制发言", rubric.forced_speak || []));
    container.appendChild(renderJudgeRubricSection("禁止发言", rubric.must_not_speak || []));
    container.appendChild(renderJudgeRubricSection("策略发言", rubric.strategic_speak || []));
    container.appendChild(renderJudgeRubricSection("优先级", rubric.priority || []));
    container.appendChild(renderJudgeRubricSection("补充要求", rubric.supplementary || []));
    return true;
  } catch (error) {
    const container = state.ui.judgeRubricContent;
    if (container) {
      container.innerHTML = "";
      const summary = document.createElement("div");
      summary.className = "rubric-summary";
      summary.textContent = "Judge rubric 加载失败，请查看后端日志。";
      container.appendChild(summary);
    }
    log(`Judge rubric 加载失败: ${error.message}`, "warning");
    return false;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 初始化
// ─────────────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  // 缓存 UI 元素
  state.ui = {
    startBtn: document.getElementById("startBtn"),
    statusText: document.getElementById("statusText"),
    transcriptContainer: document.getElementById("transcriptContainer"),
    logContainer: document.getElementById("logContainer"),
    agentStatus: document.getElementById("agentStatus"),
    stageSelect: document.getElementById("stageSelect"),
    stageSelectGroup: document.getElementById("stageSelectGroup"),
    roleModeToggle: document.getElementById("roleModeToggle"),
    roleModeHint: document.getElementById("roleModeHint"),
    generationModeToggle: document.getElementById("generationModeToggle"),
    generationModeHint: document.getElementById("generationModeHint"),
    roleSelectGroup: document.getElementById("roleSelectGroup"),
    roleSelect: document.getElementById("roleSelect"),
    exportMemoryBtn: document.getElementById("exportMemoryBtn"),
    showJudgeRubricBtn: document.getElementById("showJudgeRubricBtn"),
    manualTurnInput: document.getElementById("manualTurnInput"),
    sendManualTurnBtn: document.getElementById("sendManualTurnBtn"),
    interruptBtn: document.getElementById("interruptBtn"),
    judgeRubricContent: document.getElementById("judgeRubricContent"),
  };

  state.roleModeEnabled = Boolean(state.ui.roleModeToggle?.checked);
  state.generationModeEnabled = Boolean(state.ui.generationModeToggle?.checked);
  applyRoleModeUI();
  applyGenerationModeUI();

  // 录音按钮
  state.ui.startBtn.onclick = startRecording;
  state.ui.startBtn.disabled = true; // 等待 WebSocket 连接

  // 环节切换
  state.ui.stageSelect?.addEventListener("change", (e) => {
    if (!state.roleModeEnabled) {
      return;
    }
    sendControlMessage({ type: "set_stage", stage: e.target.value });
    log(`环节切换: ${e.target.value}`, "info");
  });

  state.ui.roleModeToggle?.addEventListener("change", (e) => {
    state.roleModeEnabled = Boolean(e.target.checked);
    applyRoleModeUI();
    sendControlMessage({ type: "set_role_mode", enabled: state.roleModeEnabled });
    if (state.roleModeEnabled && state.ui.stageSelect) {
      sendControlMessage({ type: "set_stage", stage: state.ui.stageSelect.value });
    }
    if (state.roleModeEnabled && state.ui.roleSelect) {
      sendControlMessage({ type: "set_role", role: state.ui.roleSelect.value });
    }
    log(
      state.roleModeEnabled
        ? "已开启正式辩论设定"
        : "已关闭正式辩论设定",
      "info"
    );
  });

  state.ui.generationModeToggle?.addEventListener("change", (e) => {
    state.generationModeEnabled = Boolean(e.target.checked);
    applyGenerationModeUI();
    sendControlMessage({ type: "set_generation_mode", enabled: state.generationModeEnabled });
    log(
      state.generationModeEnabled
        ? "已切换到正式 generation 模式"
        : "已切换到测试 generation 模式",
      "info"
    );
  });

  // 角色切换
  state.ui.roleSelect?.addEventListener("change", (e) => {
    if (!state.roleModeEnabled) {
      return;
    }
    sendControlMessage({ type: "set_role", role: e.target.value });
    log(`角色切换: ${e.target.value}辩`, "info");
  });

  // 导出记忆
  state.ui.exportMemoryBtn?.addEventListener("click", () => {
    sendControlMessage({ type: "export_memory" });
  });

  state.ui.showJudgeRubricBtn?.addEventListener("click", async () => {
    openModal("judgeRubricModal");
    if (!state.ui.judgeRubricContent?.dataset.loaded) {
      const loaded = await loadJudgeRubric();
      if (loaded && state.ui.judgeRubricContent) {
        state.ui.judgeRubricContent.dataset.loaded = "true";
      }
    }
  });

  state.ui.sendManualTurnBtn?.addEventListener("click", submitManualTurn);
  state.ui.manualTurnInput?.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      submitManualTurn();
    }
  });

  // 手动打断
  state.ui.interruptBtn?.addEventListener("click", () => {
    stopCurrentAudio();
    sendControlMessage({ type: "interrupt" });
    log("手动触发打断", "warning");
  });

  // 关闭 Modal
  document.getElementById("closeMemoryModal")?.addEventListener("click", () => {
    closeModal("memoryModal");
  });
  document.getElementById("closeJudgeRubricModal")?.addEventListener("click", () => {
    closeModal("judgeRubricModal");
  });

  document.getElementById("memoryModal")?.addEventListener("click", (event) => {
    if (event.target?.id === "memoryModal") {
      closeModal("memoryModal");
    }
  });
  document.getElementById("judgeRubricModal")?.addEventListener("click", (event) => {
    if (event.target?.id === "judgeRubricModal") {
      closeModal("judgeRubricModal");
    }
  });

  // 心跳检测
  setInterval(() => {
    if (state.ws?.readyState === WebSocket.OPEN) {
      sendControlMessage({ type: "ping" });
    }
  }, 30000);

  // 建立 WebSocket 连接
  connectWebSocket();

  log("前端初始化完成", "success");
});
