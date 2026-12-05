"use strict";
const byId = (id) => document.getElementById(id);
const form = byId("form"), input = byId("query"), limit = byId("limit");
const list = byId("quotes"), message = byId("message");
let pending, fieldRequest;

function status(text, error = false) {
  message.textContent = text;
  message.classList.toggle("error", error);
}

async function copyQuote(row, button) {
  const text = row.text + "\n— Ф. М. Достоевский, «" + row.work + "». " + row.chapter;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Скопировано";
    setTimeout(() => { button.textContent = "Скопировать"; }, 1600);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(button.closest("article").querySelector("blockquote"));
    selection.removeAllRanges();
    selection.addRange(range);
    status("Цитата выделена. Выберите «Копировать» в меню браузера.");
  }
}

function quoteCard(row) {
  const card = document.createElement("article");
  card.className = "card";
  const meta = document.createElement("div");
  meta.className = "card-meta";
  const chapter = document.createElement("span");
  chapter.className = "chapter";
  chapter.textContent = row.chapter;
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "copy";
  copy.textContent = "Скопировать";
  copy.addEventListener("click", () => copyQuote(row, copy));
  meta.append(chapter, copy);
  const quote = document.createElement("blockquote");
  quote.textContent = row.text;
  if (row.matched_word) {
    const matchedWord = document.createElement("p");
    matchedWord.className = "matched-word";
    matchedWord.textContent = "Слово, связанное с эмоцией: " + row.matched_word;
    card.append(meta, matchedWord, quote);
  } else {
    card.append(meta, quote);
  }
  return card;
}

async function search() {
  if (pending) pending.abort();
  const request = new AbortController();
  pending = request;
  list.replaceChildren();
  byId("results").hidden = true;
  list.setAttribute("aria-busy", "false");
  byId("count").textContent = "";
  input.removeAttribute("aria-invalid");
  const q = input.value.trim();
  document.querySelectorAll("[data-query]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.query === q.toLocaleLowerCase("ru")));
  });
  if (!q || Array.from(input.value).length > 500) {
    status(q ? "Сократите запрос до 500 символов." : "Введите эмоцию, выражение или описание эпизода.", true);
    input.setAttribute("aria-invalid", "true");
    input.focus();
    return;
  }
  list.setAttribute("aria-busy", "true");
  status("Ищем в тексте романа…");
  try {
    const response = await fetch("/search", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({query: q, top_k: Number(limit.value)}), signal: request.signal,
    });
    const body = await response.json();
    if (request !== pending) return;
    if (!response.ok) {
      if (response.status === 400) input.setAttribute("aria-invalid", "true");
      status(body.message || "Не удалось выполнить поиск.", true);
      return;
    }
    list.replaceChildren(...body.results.map(quoteCard));
    byId("results").hidden = body.results.length === 0;
    byId("count").textContent = String(body.results.length);
    document.title = q + " · Поля текста";
    status(body.results.length ? "" : "Подходящих цитат не найдено. Попробуйте другую формулировку.");
  } catch (err) {
    if (request === pending && err.name !== "AbortError") status("Связь с сервером прервалась. Повторите поиск.", true);
  } finally {
    if (request === pending) list.setAttribute("aria-busy", "false");
  }
}

function choose(query) {
  input.value = query;
  search();
}
form.addEventListener("submit", event => { event.preventDefault(); search(); });
limit.addEventListener("change", () => {
  if (input.value.trim()) search();
});
document.querySelectorAll("[data-query]").forEach(button => {
  button.addEventListener("click", () => choose(button.dataset.query));
});

async function loadFields() {
  const grid = byId("fields");
  if (grid.querySelector("button") || fieldRequest) return;
  grid.textContent = "Загружаем словарь…";
  try {
    fieldRequest = fetch("/fields");
    const response = await fieldRequest;
    if (!response.ok) throw new Error("fields");
    const fields = await response.json();
    grid.replaceChildren(...fields.map(field => {
      const button = document.createElement("button");
      button.textContent = field.label;
      const sample = document.createElement("small");
      sample.textContent = field.words.slice(0, 2).join(", ");
      button.append(sample);
      button.addEventListener("click", () => {
        byId("fields-dialog").close();
        choose(field.label.toLocaleLowerCase("ru"));
      });
      return button;
    }));
  } catch {
    grid.textContent = "Словарь недоступен. Закройте и откройте его ещё раз.";
  } finally {
    fieldRequest = null;
  }
}
document.querySelectorAll("[data-open]").forEach(button => {
  button.addEventListener("click", () => {
    const dialog = byId(button.dataset.open);
    dialog.showModal();
    if (dialog.id === "fields-dialog") loadFields();
  });
});
document.querySelectorAll("dialog").forEach(dialog => {
  dialog.querySelector(".close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    const r = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom)) dialog.close();
  });
});
input.value = "";
const url = new URL(location.href);
if (url.searchParams.has("q") || url.searchParams.has("k")) {
  url.searchParams.delete("q");
  url.searchParams.delete("k");
  history.replaceState(null, "", url);
}
