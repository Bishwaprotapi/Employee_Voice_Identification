const apiUrlInput = document.querySelector("#api-url");
const result = document.querySelector("#result");
const requestLabel = document.querySelector("#request-label");
const healthStatus = document.querySelector("#health-status");

function baseUrl() {
  return apiUrlInput.value.trim().replace(/\/$/, "");
}

function showResult(label, data) {
  requestLabel.textContent = label;
  result.textContent = JSON.stringify(data, null, 2);
}

function showIdentity(data) {
  const panel = document.querySelector("#identity-result");
  panel.hidden = false;
  if (data.identified) {
    panel.innerHTML = `<strong>✓ Identified</strong><span>${data.employee_name || "Name not saved"}</span><code>${data.employee_id}</code><small>Confidence: ${data.confidence} · threshold: ${data.threshold}</small>`;
  } else {
    panel.innerHTML = `<strong>Unknown voice</strong><span>No employee matched with enough separation from other profiles.</span><small>Best confidence: ${data.confidence} · threshold: ${data.threshold} · margin: ${data.margin}</small>`;
  }
}

function showMultipleIdentities(data) {
  const panel = document.querySelector("#identity-result");
  panel.hidden = false;
  if (data.conversations) {
    const conversationLines = data.conversations.map((conversation) => {
      const employees = conversation.unique_speakers.map((speaker) => `${speaker.employee_name || "Name not saved"} (${speaker.employee_id})`).join(", ") || "No confirmed employee";
      return `Conversation ${conversation.conversation_index} (${conversation.filename || "unnamed file"}): ${employees}`;
    });
    const commonLines = data.common_employees.length
      ? data.common_employees.map((employee) => `${employee.employee_name || "Name not saved"} (${employee.employee_id}) → conversations ${employee.conversation_indexes.join(", ")} (${employee.conversation_filenames.join(", ")})`).join("\n")
      : "No common employee was confirmed across conversations.";
    panel.textContent = `${conversationLines.join("\n")}\n\nCommon employees\n${commonLines}`;
    return;
  }
  if (!data.unique_speakers?.length) {
    panel.textContent = "No clear speaker segment was found.";
    return;
  }
  panel.textContent = data.unique_speakers.map((speaker) => {
    const person = speaker.identified ? `${speaker.employee_name || "Name not saved"} (${speaker.employee_id})` : "Unknown";
    return `${speaker.speaker_label} · ${person} · confidence: ${speaker.confidence ?? "no score"} · turns: ${speaker.turn_count}`;
  }).join("\n") + `\nDetected employees: ${data.speaker_count}`;
}

function audioBufferToWav(audioBuffer) {
  const channels = audioBuffer.numberOfChannels;
  const samples = audioBuffer.length;
  const output = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(output);
  const writeText = (offset, text) => [...text].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  writeText(0, "RIFF");
  view.setUint32(4, 36 + samples * 2, true);
  writeText(8, "WAVE"); writeText(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, audioBuffer.sampleRate, true); view.setUint32(28, audioBuffer.sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); writeText(36, "data");
  view.setUint32(40, samples * 2, true);
  for (let index = 0; index < samples; index += 1) {
    let value = 0;
    for (let channel = 0; channel < channels; channel += 1) value += audioBuffer.getChannelData(channel)[index];
    value = Math.max(-1, Math.min(1, value / channels));
    view.setInt16(44 + index * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
  }
  return new Blob([output], { type: "audio/wav" });
}

async function microphoneBlobToWav(blob) {
  const audioContext = new AudioContext();
  try {
    const audioBuffer = await audioContext.decodeAudioData(await blob.arrayBuffer());
    return audioBufferToWav(audioBuffer);
  } finally {
    await audioContext.close();
  }
}

function attachRecorder(form) {
  const slot = form.querySelector(".recorder-slot");
  if (!slot) return;
  slot.innerHTML = `<div class="recorder"><button type="button" class="record-button">● Record microphone</button><span class="record-state">Or select an audio file above</span></div><audio class="recording-preview" controls hidden></audio>`;
  const button = slot.querySelector(".record-button");
  const state = slot.querySelector(".record-state");
  const preview = slot.querySelector(".recording-preview");
  let recorder, stream, chunks = [];

  button.addEventListener("click", async () => {
    if (recorder?.state === "recording") {
      recorder.stop();
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunks = [];
      recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = async () => {
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        state.textContent = "Converting recording to WAV…";
        let wavBlob;
        try {
          wavBlob = await microphoneBlobToWav(blob);
        } catch (error) {
          button.classList.remove("recording");
          button.textContent = "● Record again";
          stream.getTracks().forEach((track) => track.stop());
          state.textContent = `Could not prepare microphone audio: ${error.message}`;
          return;
        }
        const recordedFile = new File([wavBlob], `microphone-${Date.now()}.wav`, { type: "audio/wav" });
        if (form.id === "register-form") {
          form._recordedFiles = [...(form._recordedFiles || []), recordedFile];
          form._recordedFile = form._recordedFiles.at(-1);
        } else {
          form._recordedFile = recordedFile;
        }
        form.dataset.recordedBlob = URL.createObjectURL(wavBlob);
        preview.src = form.dataset.recordedBlob;
        preview.hidden = false;
        state.textContent = form.id === "register-form"
          ? `${form._recordedFiles.length} recording ready — record 3–10 samples, then submit`
          : "Recording ready — submit this form to send it";
        button.textContent = "● Record again";
        button.classList.remove("recording");
        stream.getTracks().forEach((track) => track.stop());
      };
      recorder.start();
      button.textContent = "■ Stop recording";
      button.classList.add("recording");
      state.textContent = "Recording… speak clearly, then press Stop";
    } catch (error) {
      state.textContent = `Microphone error: ${error.message}`;
    }
  });
}

async function request(path, options = {}) {
  const response = await fetch(`${baseUrl()}${path}`, options);
  const body = await response.json().catch(() => ({ detail: "Server did not return JSON" }));
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}

function submitForm(id, action) {
  document.querySelector(id).addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const button = form.querySelector("button");
    button.disabled = true;
    try {
      const formData = new FormData(form);
      const recordedFiles = form.id === "register-form" ? form._recordedFiles : [form._recordedFile].filter(Boolean);
      if (recordedFiles?.length) {
        formData.delete("voice");
        recordedFiles.forEach((file) => formData.append("voice", file));
      }
      const selectedFiles = formData.getAll("voice").filter((file) => file instanceof File && file.size > 0);
      if (selectedFiles.length === 0) {
        throw new Error("Select a voice file or record from the microphone first");
      }
      if (form.id === "register-form" && (selectedFiles.length < 3 || selectedFiles.length > 10)) {
        throw new Error("New employee registration requires 3 to 10 voice samples");
      }
      const data = await action(formData);
      showResult("Success", data);
      form.reset();
      form._recordedFile = null;
      form._recordedFiles = [];
    } catch (error) {
      showResult("Request failed", { error: error.message });
    } finally {
      button.disabled = false;
    }
  });
}

document.querySelector("#health-button").addEventListener("click", async () => {
  healthStatus.textContent = "Checking…";
  try {
    const data = await request("/health");
    healthStatus.textContent = `Connected · ${data.database} · match threshold ${data.threshold}`;
    showResult("Health check", data);
  } catch (error) {
    healthStatus.textContent = `Not connected: ${error.message}`;
  }
});

document.querySelectorAll("form").forEach(attachRecorder);

submitForm("#register-form", (formData) => {
  const voices = formData.getAll("voice").filter((file) => file instanceof File && file.size > 0);
  const registrationData = new FormData();
  registrationData.append("employee_id", formData.get("employee_id"));
  if (formData.get("employee_name")) registrationData.append("employee_name", formData.get("employee_name"));
  voices.forEach((file) => registrationData.append("voice", file));
  return request("/voice/register", { method: "POST", body: registrationData });
});
submitForm("#identify-form", async (formData) => {
  const multipleSpeakers = formData.get("multi_speaker") === "on";
  const conversationCount = formData.getAll("voice").filter((file) => file instanceof File && file.size > 0).length;
  formData.set("multi_speaker", multipleSpeakers ? "true" : "false");
  if (multipleSpeakers || conversationCount > 1) formData.append("min_speakers", "2");
  const data = await request("/voice/identify", { method: "POST", body: formData });
  if (multipleSpeakers || data.conversations) showMultipleIdentities(data);
  else showIdentity(data);
  return data;
});
submitForm("#update-form", (formData) => {
  const employeeId = formData.get("employee_id").trim().toUpperCase();
  formData.delete("employee_id");
  return request(`/voice/${encodeURIComponent(employeeId)}`, { method: "PUT", body: formData });
});
submitForm("#delete-form", (formData) => {
  const employeeId = formData.get("employee_id").trim().toUpperCase();
  if (!confirm(`Delete voice profile for ${employeeId}?`)) return Promise.reject(new Error("Delete cancelled"));
  return request(`/voice/${encodeURIComponent(employeeId)}`, { method: "DELETE" });
});
