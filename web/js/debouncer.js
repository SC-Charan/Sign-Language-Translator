/**
 * Confidence-gated rolling consensus debouncer — exact port of backend.py Debouncer.
 */

export const ASL_HINTS = {
  A: "Fist · thumb rests on side",
  B: "4 fingers upright · thumb folded in",
  C: "Curved C shape (thumb & fingers)",
  D: "Index up · others curve to thumb",
  E: "Fingers bent · thumb tucked under",
  F: "Index & thumb circle · others up",
  G: "Index points sideways · thumb parallel",
  H: "Index & middle point sideways",
  I: "Pinky finger only upright",
  K: "Index & middle up · thumb between",
  L: "L-shape: index up · thumb out",
  M: "3 fingers over thumb",
  N: "2 fingers over thumb",
  O: "Fingers & thumb form an O",
  P: "K shape pointed down",
  Q: "G shape pointed down",
  R: "Index & middle crossed",
  S: "Fist · thumb over fingers",
  T: "Thumb between index & middle",
  U: "Index & middle up together",
  V: "Peace sign: index & middle apart",
  W: "Index, middle & ring up apart",
  X: "Index hooked / crooked",
  Y: "Thumb & pinky out · 'hang loose'",
};

export class Debouncer {
  /**
   * @param {number} window
   * @param {number} minVotes
   * @param {() => number} nowFn Clock returning seconds
   */
  constructor(window = 9, minVotes = 5, nowFn = () => Date.now() / 1000) {
    this.window = window;
    this.minVotes = minVotes;
    this.nowFn = nowFn;
    this.history = [];
    this.stableChar = null;
    this.stableFrames = 0;
    this.committed = false;
    this.commitTime = 0.0;
  }

  reset() {
    this.history = [];
    this.stableChar = null;
    this.stableFrames = 0;
    this.committed = false;
  }

  update(char, conf, handPresent, reqFrames = 9, minConf = 0.55, repeatCooldown = 1.0) {
    const now = this.nowFn();
    this.history.push(char);
    if (this.history.length > this.window) {
      this.history.shift();
    }

    if (!handPresent) {
      this.stableChar = null;
      this.stableFrames = 0;
      this.committed = false;
      return { displayChar: null, progress: 0.0, committedChar: null, note: "Show a hand sign to begin" };
    }

    const counts = new Map();
    for (const c of this.history) {
      if (c !== null && c !== undefined) {
        counts.set(c, (counts.get(c) || 0) + 1);
      }
    }
    if (counts.size === 0) {
      this.stableChar = null;
      this.stableFrames = 0;
      this.committed = false;
      return { displayChar: null, progress: 0.0, committedChar: null, note: "Detecting hand pose..." };
    }

    let topChar = null;
    let topCount = 0;
    for (const [c, cnt] of counts.entries()) {
      if (cnt > topCount) {
        topChar = c;
        topCount = cnt;
      }
    }

    if (topCount < this.minVotes) {
      this.stableFrames = Math.max(0, this.stableFrames - 1);
      return {
        displayChar: topChar,
        progress: this.stableFrames / Math.max(1, reqFrames),
        committedChar: null,
        note: ASL_HINTS[topChar] || "",
      };
    }

    if (this.stableChar !== topChar) {
      this.stableChar = topChar;
      this.stableFrames = 0;
      this.committed = false;
    }

    if (this.committed) {
      if (repeatCooldown > 0 && now - this.commitTime >= repeatCooldown) {
        this.committed = false;
        this.stableFrames = 0;
      } else {
        return {
          displayChar: topChar,
          progress: 1.0,
          committedChar: null,
          note: `Hold steady to repeat '${topChar}' or change sign`,
        };
      }
    }

    const cVal = conf || 0.0;
    if (cVal < minConf) {
      this.stableFrames = Math.max(0, this.stableFrames - 1);
      return {
        displayChar: topChar,
        progress: this.stableFrames / Math.max(1, reqFrames),
        committedChar: null,
        note: `Hold clearer (${Math.trunc(cVal * 100)}% < ${Math.trunc(minConf * 100)}%)`,
      };
    }

    this.stableFrames += 1;
    const prog = Math.min(this.stableFrames / Math.max(1, reqFrames), 1.0);
    if (this.stableFrames >= reqFrames) {
      this.committed = true;
      this.commitTime = now;
      return {
        displayChar: topChar,
        progress: 1.0,
        committedChar: topChar,
        note: ASL_HINTS[topChar] || "",
      };
    }

    return {
      displayChar: topChar,
      progress: prog,
      committedChar: null,
      note: ASL_HINTS[topChar] || "",
    };
  }
}
