/* Fil audio du navigateur : regroupe le son du micro par blocs et les transmet à la page. Rien n'est gardé ici. */
registerProcessor("capture", class extends AudioWorkletProcessor {
  block = new Float32Array(1024);
  size = 0;
  process([input]) {
    const channel = input[0];
    if (channel) {
      this.block.set(channel, this.size); this.size += channel.length;          // 1024 est un multiple de 128
      if (this.size >= this.block.length) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(1024); this.size = 0;
      }
    }
    return true;
  }
});
