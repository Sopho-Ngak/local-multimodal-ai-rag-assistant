document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("chat-form");
  const question = document.getElementById("chat-question");
  const send = document.getElementById("send-message");
  const newChat = document.getElementById("new-chat");
  const welcome = document.getElementById("chat-welcome");
  const messages = document.getElementById("chat-messages");
  const scroll = document.getElementById("chat-scroll");
  const error = document.getElementById("chat-error");
  const csrf = document.querySelector('meta[name="csrf-token"]').content;
  const prompts = document.querySelectorAll(".prompt-card");
  let busy = false;

  function scrollToLatest() {
    scroll.scrollTop = scroll.scrollHeight;
  }

  function updateComposer() {
    question.style.height = "auto";
    question.style.height = `${Math.min(question.scrollHeight, 130)}px`;
    send.disabled = busy || !question.value.trim();
  }

  function setBusy(value) {
    busy = value;
    question.disabled = value;
    newChat.disabled = value;
    prompts.forEach((button) => { button.disabled = value; });
    form.setAttribute("aria-busy", String(value));
    updateComposer();
  }

  function addMessage(role, text = "") {
    const article = document.createElement("article");
    article.className = `chat-message is-${role}`;
    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = role === "user" ? "You" : "✳";
    const body = document.createElement("div");
    body.className = "message-body";
    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = role === "user" ? "You" : "Sopho";
    const content = document.createElement("div");
    content.className = `message-text ${role === "user" ? "user-text" : "stream-text"}`;
    content.textContent = text;
    body.append(label, content);
    article.append(avatar, body);
    messages.append(article);
    welcome.hidden = true;
    scrollToLatest();
    return { article, body, content };
  }

  function addThinking(body) {
    const status = document.createElement("div");
    status.className = "thinking";
    status.setAttribute("role", "status");
    const dots = document.createElement("span");
    dots.className = "thinking-dots";
    dots.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 3; i++) dots.append(document.createElement("i"));
    const text = document.createElement("span");
    text.textContent = "Connecting to Sopho...";
    status.append(dots, text);
    body.insertBefore(status, body.querySelector(".message-text"));
    return { status, text };
  }

  function addSources(body, sources, media, tools) {
    const panel = document.createElement("div");
    panel.className = "source-panel";
    const heading = document.createElement("div");
    heading.className = "source-heading";
    heading.textContent = "Retrieved context";
    panel.append(heading);
    if (sources.length) {
      const list = document.createElement("div");
      list.className = "source-list";
      for (const source of sources) {
        const card = document.createElement("details");
        card.className = "source-card";
        const title = document.createElement("summary");
        const page = source.metadata?.page;
        title.textContent = [source.filename, page != null ? `page ${page}` : null, source.modality]
          .filter(Boolean).join(" · ");
        const excerpt = document.createElement("div");
        excerpt.className = "source-excerpt";
        excerpt.textContent = source.content || "No text excerpt is available for this source.";
        card.append(title, excerpt);
        list.append(card);
      }
      panel.append(list);
    } else {
      const empty = document.createElement("div");
      empty.className = "source-empty";
      empty.textContent = "No matching knowledge was retrieved for this response.";
      panel.append(empty);
    }

    if (media.length) {
      const list = document.createElement("div");
      list.className = "media-list";
      for (const item of media) {
        const card = document.createElement("div");
        card.className = "media-card";
        let url;
        try {
          url = new URL(item.url, window.location.origin);
        } catch (e) {
          url = null;
        }
        if (url && url.origin === window.location.origin && url.pathname.startsWith("/uploads/") && ["image", "video", "audio"].includes(item.type)) {
          const preview = document.createElement(item.type === "image" ? "img" : item.type);
          preview.src = url.href;
          if (item.type === "image") preview.alt = item.caption || item.filename || "Retrieved image";
          else {
            preview.controls = true;
            preview.preload = "metadata";
          }
          card.append(preview);
        } else {
          const unavailable = document.createElement("div");
          unavailable.textContent = "Media preview unavailable.";
          card.append(unavailable);
        }
        const caption = document.createElement("span");
        caption.textContent = item.caption || item.filename || "Retrieved media";
        card.append(caption);
        list.append(card);
      }
      panel.append(list);
    }
    if (tools.length) {
      const note = document.createElement("div");
      note.className = "tool-note";
      note.textContent = `Tools used: ${tools.join(", ")}`;
      panel.append(note);
    }
    body.append(panel);
  }

  async function post(url, payload) {
    const response = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
      body: JSON.stringify(payload),
    });
    if (response.redirected && new URL(response.url).pathname === "/login") {
      window.location.assign("/login");
      throw new Error("Your session has expired. Please sign in again.");
    }
    if (!response.ok) {
      const type = response.headers.get("content-type") || "";
      const data = type.includes("application/json") ? await response.json() : null;
      throw new Error(typeof data?.detail === "string" ? data.detail : `Request failed (${response.status}). Please try again.`);
    }
    return response;
  }

  async function readAnswer(response, assistant, thinking) {
    if (!response.body) throw new Error("The assistant response could not be streamed.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let complete = false;
    while (true) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const data = frame.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trimStart()).join("\n");
        if (!data) continue;
        const event = JSON.parse(data);
        if (event.type === "status") thinking.text.textContent = event.message;
        else if (event.type === "delta") {
          assistant.content.textContent += event.text;
          thinking.text.textContent = "Sopho is answering...";
        } else if (event.type === "reset") {
          assistant.content.textContent = "";
        } else if (event.type === "error") {
          throw new Error(event.message);
        } else if (event.type === "done") {
          if (typeof event.answer_html !== "string" || !Array.isArray(event.sources) || !Array.isArray(event.media) || !Array.isArray(event.tools_used)) {
            throw new Error("The assistant returned an invalid response.");
          }
          thinking.status.remove();
          assistant.content.className = "message-text markdown";
          assistant.content.innerHTML = event.answer_html;
          addSources(assistant.body, event.sources, event.media, event.tools_used);
          complete = true;
        }
        scrollToLatest();
      }
      if (done) break;
    }
    if (!complete) throw new Error("The answer was interrupted. Please try again.");
  }

  question.addEventListener("input", updateComposer);
  question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!send.disabled) form.requestSubmit();
    }
  });
  prompts.forEach((button) => button.addEventListener("click", () => {
    question.value = button.dataset.prompt;
    updateComposer();
    question.focus();
  }));
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = question.value.trim();
    if (busy || !text) return;
    error.hidden = true;
    const user = addMessage("user", text);
    const assistant = addMessage("assistant");
    const thinking = addThinking(assistant.body);
    question.value = "";
    setBusy(true);
    try {
      const response = await post("/admin/chat/messages", { question: text });
      await readAnswer(response, assistant, thinking);
    } catch (e) {
      thinking.status.remove();
      assistant.content.classList.remove("stream-text");
      if (!assistant.content.textContent) {
        user.article.remove();
        assistant.article.remove();
        welcome.hidden = messages.children.length > 0;
      }
      question.value = text;
      error.textContent = e instanceof Error ? e.message : "The assistant could not complete its answer.";
      error.hidden = false;
    } finally {
      setBusy(false);
      question.focus();
      scrollToLatest();
    }
  });
  newChat.addEventListener("click", async () => {
    if (busy) return;
    error.hidden = true;
    setBusy(true);
    try {
      await post("/admin/chat/new", {});
      messages.replaceChildren();
      welcome.hidden = false;
      question.value = "";
    } catch (e) {
      error.textContent = e instanceof Error ? e.message : "Could not start a new conversation.";
      error.hidden = false;
    } finally {
      setBusy(false);
      question.focus();
    }
  });
  updateComposer();
  scrollToLatest();
});
