/**
 * audio-processor.js — AudioWorklet PCM 处理器
 *
 * 用于低延迟捕获麦克风音频并转换为 PCM 数据。
 * 必须通过 audioContext.audioWorklet.addModule() 加载。
 */

class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bufferSize = 2048; // 累积到一定大小再发送，减少消息频率
    this.buffer = new Float32Array(this.bufferSize);
    this.bufferIndex = 0;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    if (!input || !input[0]) {
      return true;
    }

    const channelData = input[0]; // 单声道

    for (let i = 0; i < channelData.length; i++) {
      this.buffer[this.bufferIndex++] = channelData[i];

      if (this.bufferIndex >= this.bufferSize) {
        // 发送累积的音频数据到主线程
        this.port.postMessage(this.buffer.slice(0, this.bufferIndex));
        this.bufferIndex = 0;
      }
    }

    return true; // 保持处理器活跃
  }
}

registerProcessor("pcm-processor", PCMProcessor);
