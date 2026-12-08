"use strict";

const byId = (id) => document.getElementById(id);
const view = {
  accounts: [], user: null, saved: {}, conversation: null, conversationUnavailable: false,
  turn: null, sending: null, tickets: null, submission: null, busy: false,
};
const loginSignal = "aftersales:account-changed";
const businessNames = { RETURN: "退货", LOGISTICS_EXCEPTION: "物流异常" };
const conversationLabels = {
  IDLE: "",
  RUNNING: "会话正在处理，可刷新状态查看进度",
  WAITING_FOR_INPUT: "等待补充信息",
  WAITING_FOR_CONFIRMATION: "等待确认",
  FAILED: "上一轮处理失败，可以继续发送消息",
  INTERRUPTED: "上一轮处理已中断，可以继续发送消息",
};
const turnLabels = { RUNNING: "处理中", SUCCEEDED: "处理完成", FAILED: "处理失败", INTERRUPTED: "已中断" };
const orderPrompt = /(^|\n)请回复序号或完整订单号，选择一笔订单：(?:\n\d+\. [^\n]+ \| 订单号：order_[\w-]+ \| 购买时间：[^\n]+)+/;
const proposalEvidence = /\n政策依据《[^\n]+》（版本 (\d+)） · [^\n]+（([\w-]+)）\n[\s\S]*?\n原文位置 [^\n]+/g;
const consultationEvidence = /\n依据：《[^\n]+》·[^\n]+（([\w-]+)，版本(\d+)，出处：[^\n]+）\n原文：[^\n]+(?:(?!\n依据：《)\n[^\n]+)*/g;
const formatDate = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });
const compactLayout = matchMedia("(max-width: 48rem)");
const desktopSidebar = byId("desktop-sidebar");
const mobileSidebar = byId("mobile-sidebar");
const sidebarToggle = byId("sidebar-toggle");

function syncSidebar() {
  const compact = compactLayout.matches;
  const sidebar = compact ? mobileSidebar : desktopSidebar;
  const content = byId("sidebar-content");
  if (content.parentElement !== sidebar) {
    const hadFocus = content.contains(document.activeElement);
    mobileSidebar.close();
    sidebar.append(content);
    if (hadFocus) sidebarToggle.focus();
  }
  sidebarToggle.setAttribute("aria-controls", sidebar.id);
  sidebarToggle.setAttribute("aria-expanded", String(compact ? mobileSidebar.open : !desktopSidebar.hidden));
}

class ApiError extends Error {
  constructor(status, payload) {
    const message = payload?.message ?? payload?.detail?.message ?? payload?.detail;
    super(typeof message === "string" ? message : "请求暂不可用，请稍后重试。");
    this.status = status;
    this.payload = payload;
  }
}

async function api(path, { method = "GET", body, timeout = 12000 } = {}) {
  let response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      body: body === undefined ? undefined : JSON.stringify(body),
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      cache: "no-store",
      signal: AbortSignal.timeout(timeout),
    });
  } catch {
    throw new ApiError(0, { message: "连接暂不可用，请稍后刷新状态。" });
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok || payload === null) throw new ApiError(response.status, payload);
  return payload;
}

function savedKey(user) {
  return `aftersales:workspace:${user.id}`;
}

function save() {
  // 这些编号只供重查。暂存未取得结果的消息请求，以便刷新后用同一编号重试。
  sessionStorage.setItem(savedKey(view.user), JSON.stringify(view.saved));
}

function clearWorkspace() {
  view.user = null;
  view.saved = {};
  view.conversation = null;
  view.conversationUnavailable = false;
  view.turn = null;
  view.sending = null;
  view.tickets = null;
  view.submission = null;
  byId("message").value = "";
  byId("details").close();
  byId("detail-heading").textContent = "";
  byId("detail-body").replaceChildren();
  render();
}

function setNotice(message, error = false) {
  byId("notice").textContent = message;
  byId("notice").dataset.error = String(error);
}

function setUser(user) {
  if (view.user?.id !== user?.id) clearWorkspace();
  if (user && !view.user) {
    view.user = user;
    try {
      view.saved = JSON.parse(sessionStorage.getItem(savedKey(user))) ?? {};
    } catch {
      view.saved = {};
    }
  }
  byId("account").value = user?.id ?? "";
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function actionButton(label, onClick) {
  const button = element("button", label, "secondary");
  button.type = "button";
  button.addEventListener("click", onClick);
  return button;
}

function showFields(target, fields) {
  target.replaceChildren(...fields.flatMap(([label, value]) => [
    element("dt", label), element("dd", value),
  ]));
}

function dateLabel(value) {
  return formatDate.format(new Date(value));
}

function showDialog(title, ...contents) {
  byId("detail-heading").textContent = title;
  byId("detail-body").replaceChildren(...contents);
  if (!byId("details").open) byId("details").showModal();
}

function openSource(sourceId, version) {
  return run("正在读取政策原文…", async () => {
    const path = `/policy-sources/${encodeURIComponent(sourceId)}?version=${encodeURIComponent(version)}`;
    const source = await api(path);
    const metadata = element("dl", undefined, "fields");
    showFields(metadata, [
      ["来源", source.source_title], ["条款", `${source.source_id} · 版本 ${source.version}`],
      ["位置", source.source_location],
    ]);
    showDialog(source.title, metadata, element("p", source.content, "policy-text"));
  });
}

function openTicket(ticketId) {
  mobileSidebar.close();
  return run("正在读取工单详情…", async () => {
    const ticket = await api(`/tickets/${encodeURIComponent(ticketId)}`);
    const fields = element("dl", undefined, "fields");
    showFields(fields, [
      ["工单编号", ticket.ticket_id], ["订单", ticket.order_id],
      ["申请类型", businessNames[ticket.business_type]], ["申请原因", ticket.reason],
      ["状态", "已提交"], ["提交时间", dateLabel(ticket.created_at)],
    ]);
    const contents = [fields];
    const evidence = ticket.evidence;
    if (evidence?.eligibility_reason) contents.push(element("p", evidence.eligibility_reason));
    const policy = evidence?.policy;
    if (policy) {
      contents.push(element("h3", policy.title), element("p", policy.content, "policy-text"));
      contents.push(element("p", `${policy.policy_clause_id} · 版本 ${policy.policy_version}`, "muted"));
    }
    showDialog("工单详情", ...contents);
  });
}

function renderAssistantReply(item, content, { batch, proposal, sources, status, latest }) {
  // 识别服务端生成的格式。缺少本轮卡片时，保留仍待用户选择的文字选项。
  if (batch || !latest || status !== "WAITING_FOR_INPUT") {
    content = content.replace(orderPrompt, "$1已找到可选订单。");
  }
  const previousEvidence = [];
  const moveEvidence = (reference, id, version) => {
    if (!sources.has(`${id}:${version}`)) previousEvidence.push(reference.trim());
    return "";
  };
  content = content
    .replace(proposalEvidence, (reference, version, id) => moveEvidence(reference, id, version))
    .replace(consultationEvidence, moveEvidence);
  if (latest && proposal) {
    const judgment = `订单 ${proposal.order_id} 符合${businessNames[proposal.business_type]}资格。${proposal.eligibility_reason}`;
    if (content.endsWith(judgment)) {
      content = content.slice(0, -judgment.length) + "已生成待确认方案，请查看下方卡片。";
    }
  }
  item.append(element("p", content, "body"));
  if (previousEvidence.length) {
    const details = element("details", undefined, "message-evidence");
    details.append(element("summary", "政策依据"), element("p", previousEvidence.join("\n\n"), "body"));
    item.append(details);
  }
}

function pendingText(pending) {
  return pending.endpoint === "messages" ? pending.body.message : `选择 ${pending.body.order_id}`;
}

function renderMessages(messages, context) {
  const list = byId("messages");
  const { batch, proposal, pending, thinking, status } = context;
  const renderState = [messages, batch, proposal, pending, thinking, status, view.turn?.sources];
  if (list.renderState && renderState.every((value, index) => value === list.renderState[index])) return false;
  list.renderState = renderState;
  const items = (messages ?? []).map(({ role, content }, index) => {
    const item = element("li", undefined, role === "user" ? "user" : "assistant");
    // 回复、原因和原文都当作纯文本写入，避免把资料或模型内容交给 HTML 解析器。
    item.append(element("p", role === "user" ? "你" : "售后助手", "author"));
    if (role === "user") item.append(element("p", content, "body"));
    else renderAssistantReply(item, content, { ...context, latest: index === messages.length - 1 });
    return item;
  });
  if (pending) {
    const item = element("li", undefined, "user");
    item.append(element("p", "你", "author"), element("p", pendingText(pending), "body"));
    items.push(item);
  }
  if (thinking) {
    const item = element("li", undefined, "assistant thinking");
    const indicator = element("p", "正在思考", "body");
    indicator.setAttribute("role", "status");
    item.append(element("p", "售后助手", "author"), indicator);
    items.push(item);
  }
  list.hidden = !items.length;
  list.replaceChildren(...items);
  return true;
}

function renderSources(proposal) {
  const sources = new Map();
  const policy = proposal?.policy;
  if (policy) {
    const id = policy.policy_clause_id;
    const version = policy.policy_version;
    sources.set(`${id}:${version}`, { source_id: id, version, label: policy.title });
  }
  for (const source of view.turn?.sources ?? []) {
    const key = `${source.source_id}:${source.version}`;
    if (!sources.has(key)) sources.set(key, source);
  }
  const links = Array.from(sources.values(), ({ source_id, version, label }) => actionButton(
    `${label ?? source_id}\n查看原文 · 版本 ${version}`, () => openSource(source_id, version),
  ));
  byId("policy-references").hidden = !links.length;
  byId("sources").replaceChildren(...links);
  return sources;
}

function render() {
  const conversation = view.conversation;
  const proposal = view.conversationUnavailable ? null : conversation?.proposal;
  const batch = view.conversationUnavailable ? null : conversation?.candidate_batch;
  const submission = view.submission;
  const messages = conversation?.messages ?? null;
  const pending = view.sending ?? view.saved.pendingMessage;
  const thinking = Boolean(view.sending) || conversation?.status === "RUNNING";
  const signedIn = Boolean(view.user);
  const accountForm = byId("account-form");
  const accountSlot = byId(signedIn ? "toolbar-account" : "welcome-account");
  if (accountForm.parentElement !== accountSlot) accountSlot.append(accountForm);
  byId("workspace").hidden = !signedIn;
  byId("welcome").hidden = signedIn;
  byId("switch-account").textContent = view.user ? "切换" : "进入";
  byId("current-conversation").hidden = !signedIn;
  const firstMessage = messages?.find(({ role }) => role === "user");
  const firstText = firstMessage?.content ?? (pending ? pendingText(pending) : "");
  byId("conversation-label").textContent = firstText.split("\n", 1)[0].trim() || "新对话";
  const hasContent = Boolean(messages?.length || pending || thinking || batch || proposal || submission);
  byId("chat-start").hidden = hasContent;
  byId("conversation-status").textContent = view.sending ? "" : view.conversationUnavailable
    ? "会话状态暂不可用，请刷新后继续"
    : conversationLabels[conversation?.status ?? "IDLE"];
  const sources = renderSources(proposal);
  const messagesChanged = renderMessages(messages, { batch, proposal, pending, thinking, sources, status: conversation?.status });

  byId("candidates").hidden = !batch || thinking;
  byId("candidate-list").replaceChildren(...(batch?.orders ?? []).map((order) => actionButton(
    `${order.product_name} · ${order.order_id}\n购买时间 ${dateLabel(order.purchased_at)}`,
    () => sendTurn("selection", { batch_id: batch.batch_id, order_id: order.order_id }),
  )));

  byId("confirmation").hidden = !proposal || thinking;
  showFields(byId("proposal-fields"), proposal ? [
    ["订单", proposal.order_id], ["申请类型", businessNames[proposal.business_type]],
    ["申请原因", proposal.reason], ["资格说明", proposal.eligibility_reason],
    ["有效期至", dateLabel(proposal.expires_at)],
  ] : []);

  byId("submission").hidden = !submission;
  byId("submission-text").textContent = submission?.message ?? "";
  byId("check-submission").hidden = !submission || Boolean(submission.ticketId);
  byId("submitted-ticket").hidden = !submission?.ticketId;

  const tickets = view.tickets?.map((ticket) => {
    const id = ticket.ticket_id;
    const shortId = id.length > 13 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id;
    const button = actionButton(`${businessNames[ticket.business_type]} · ${ticket.order_id}\n工单编号 ${shortId}`,
      () => openTicket(id));
    button.title = `工单编号 ${id}`;
    return button;
  });
  let emptyText = "暂无已提交的工单。";
  if (!signedIn) emptyText = "选择账号后可查看工单。";
  else if (view.tickets === null) emptyText = "尚未读取工单，请刷新状态。";
  byId("tickets").replaceChildren(...(tickets?.length ? tickets : [element("p", emptyText, "muted")]));

  const turn = view.turn;
  byId("execution").hidden = !turn && !pending && !thinking;
  byId("summary").textContent = thinking ? "处理中"
    : pending ? "消息结果待核查。可以刷新状态或用原消息重试。"
    : turn ? `${turnLabels[turn.status]}\n模型调用 ${turn.model_calls} 次\n工具调用 ${turn.tool_calls} 次`
    : "发送消息后可查看本轮调用情况。";
  syncControls();
  if (messagesChanged) {
    const scroll = byId("chat-scroll");
    if (thinking) byId("messages").lastElementChild.scrollIntoView({ block: "end" });
    else scroll.scrollTop = hasContent ? scroll.scrollHeight : 0;
  }
}

function syncControls() {
  const busy = view.busy;
  const waiting = view.conversationUnavailable || view.conversation?.status === "RUNNING";
  const hasPending = Boolean(view.saved.pendingMessage);
  const message = byId("message");
  for (const button of document.querySelectorAll("#workspace button, #tickets button")) button.disabled = busy;
  for (const button of document.querySelectorAll("#candidate-list button, #confirmation button")) {
    button.disabled = busy || waiting || hasPending;
  }
  byId("new-conversation").disabled = busy || !view.user;
  byId("account").disabled = busy || !view.accounts.length;
  byId("switch-account").disabled = busy || !byId("account").value || byId("account").value === view.user?.id;
  byId("refresh").disabled = busy;
  message.disabled = busy || waiting || hasPending;
  byId("send").disabled = message.disabled || !message.value.trim();
  byId("retry-message").hidden = !hasPending || view.conversation?.status === "RUNNING";
  byId("retry-message").disabled = busy || waiting;
  for (const button of document.querySelectorAll("[data-prompt]")) button.disabled = message.disabled;
}

async function run(waiting, action) {
  if (view.busy) return;
  view.busy = true;
  syncControls();
  setNotice(waiting);
  try {
    const message = await action();
    setNotice(message ?? "");
  } catch (error) {
    if (error.status === 401) setUser(null);
    setNotice(error instanceof ApiError ? error.message : "页面操作遇到问题，请刷新状态。", true);
    if (!(error instanceof ApiError)) console.error(error);
  } finally {
    view.busy = false;
    render();
  }
}

function conversationPath() {
  return `/conversations/${encodeURIComponent(view.saved.conversationId)}`;
}

async function createConversation() {
  const conversation = await api("/conversations", { method: "POST" });
  view.conversation = conversation;
  view.conversationUnavailable = false;
  view.turn = null;
  view.saved.conversationId = conversation.conversation_id;
  delete view.saved.messageId;
  delete view.saved.pendingMessage;
  if (view.submission?.ticketId) {
    // 新会话从待办理状态开始，已有工单仍可在列表查看。
    delete view.saved.confirmationId;
    view.submission = null;
  }
  save();
}

async function loadConversation() {
  if (!view.saved.conversationId) return;
  view.conversationUnavailable = true;
  let conversation;
  try {
    conversation = await api(conversationPath());
  } catch (error) {
    if (error.status !== 404) throw error;
    conversation = null;
    view.turn = null;
    delete view.saved.conversationId;
    delete view.saved.messageId;
    delete view.saved.pendingMessage;
    save();
  }
  const pendingId = view.saved.pendingMessage?.body.client_message_id;
  if (pendingId && (view.turn?.client_message_id !== pendingId || view.turn.status === "RUNNING")) {
    // 核查期间后台可能已完成该轮。重新取快照，避免回显和已保存消息同时出现。
    await lookupTurn();
    if (view.turn?.client_message_id === pendingId && view.turn.status !== "RUNNING") {
      conversation = await api(conversationPath());
    }
  }
  if (pendingId && view.turn?.client_message_id === pendingId && view.turn.status !== "RUNNING") {
    delete view.saved.pendingMessage;
    save();
  }
  view.conversation = conversation;
  view.conversationUnavailable = false;
}

function rememberTurn(turn) {
  view.turn = turn;
  view.saved.messageId = turn.client_message_id;
  save();
}

async function lookupTurn() {
  const id = view.saved.pendingMessage?.body.client_message_id ?? view.saved.messageId;
  if (!id) return;
  try {
    rememberTurn(await api(`${conversationPath()}/messages/${encodeURIComponent(id)}`));
  } catch (error) {
    if (error.status !== 404) throw error;
    // 暂未登记时保留原请求，以便以后按原编号重试。
  }
}

async function submitTurn(pending) {
  view.saved.pendingMessage = pending;
  save();
  view.conversationUnavailable = true;
  let notice;
  let checkResult = false;
  try {
    const turn = await api(`${conversationPath()}/${pending.endpoint}`, {
      method: "POST", body: pending.body, timeout: 70000,
    });
    rememberTurn(turn);
  } catch (error) {
    if (error.payload?.client_message_id === pending.body.client_message_id) {
      rememberTurn(error.payload);
      notice = error.message;
    } else if ([0, 200, 202].includes(error.status) || error.status >= 500) {
      checkResult = true;
    } else {
      if (error.status === 401) throw error;
      delete view.saved.pendingMessage;
      save();
      notice = error.message;
    }
  }
  await loadConversation();
  view.sending = null;
  render();
  await loadTickets();
  if (checkResult) return view.turn?.client_message_id === pending.body.client_message_id
    ? "已核查本轮消息状态。" : "暂未查到消息结果。可以用原消息重试。";
  return notice;
}

function showAndSubmitTurn(pending) {
  return run("", async () => {
    view.sending = pending;
    const message = byId("message");
    if (pending.endpoint === "messages") message.value = "";
    render();
    try {
      if (!view.conversation) await createConversation();
      return await submitTurn(pending);
    } finally {
      view.sending = null;
      const succeeded = view.turn?.client_message_id === pending.body.client_message_id && view.turn.status === "SUCCEEDED";
      if (pending.endpoint === "messages" && !view.saved.pendingMessage && !succeeded) message.value = pending.body.message;
    }
  });
}

function sendTurn(endpoint, fields) {
  return showAndSubmitTurn({ endpoint, body: { client_message_id: crypto.randomUUID(), ...fields } });
}

function submitted(ticketId) {
  view.submission = { ticketId, message: `已提交，工单编号 ${ticketId}` };
}

async function lookupSubmission() {
  if (!view.saved.confirmationId) return;
  try {
    const result = await api(`/proposals/${encodeURIComponent(view.saved.confirmationId)}/submission`);
    submitted(result.ticket.ticket_id);
  } catch (error) {
    if (error.status === 401) throw error;
    view.submission = { message: error.status === 404
      ? "暂未查到已提交的工单。可以稍后核查此方案。"
      : "暂时无法核查此方案的提交结果，请稍后再试。" };
  }
}

async function confirmProposal() {
  const proposal = view.conversation?.proposal;
  if (!proposal) return;
  return run("正在提交申请…", async () => {
    view.saved.confirmationId = proposal.proposal_id;
    save();
    view.submission = { message: "提交结果待核查。" };
    view.conversationUnavailable = true;
    let notice;
    try {
      const result = await api(`/proposals/${encodeURIComponent(proposal.proposal_id)}/confirm`, { method: "POST" });
      if (result.status === "SUBMITTED" && result.ticket_id) submitted(result.ticket_id);
      else await lookupSubmission();
    } catch (error) {
      if (error.status === 401) throw error;
      await lookupSubmission();
      if (!view.submission.ticketId && error.status === 409) notice = error.message;
    }
    await loadConversation();
    await loadTickets();
    return notice;
  });
}

async function loadTickets() {
  view.tickets = null;
  view.tickets = await api("/tickets");
}

async function reloadWorkspace() {
  if (!view.user) return;
  await lookupTurn();
  await loadConversation();
  await lookupSubmission();
  await loadTickets();
}

async function restore() {
  if (!view.accounts.length) {
    view.accounts = await api("/demo-users");
    byId("account").append(...view.accounts.map((user) => new Option(user.display_name, user.id)));
  }
  const user = await api("/me").catch((error) => {
    if (error.status === 401) return null;
    throw error;
  });
  setUser(user);
  await reloadWorkspace();
}

byId("account").addEventListener("change", syncControls);
byId("account-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const userId = byId("account").value;
  if (!userId || userId === view.user?.id) return;
  await run("正在切换演示账号…", async () => {
    clearWorkspace();
    const user = await api("/demo-login", { method: "POST", body: { user_id: userId } });
    localStorage.setItem(loginSignal, crypto.randomUUID());
    setUser(user);
    await reloadWorkspace();
  });
  if (view.user?.id === userId) byId("chat-scroll").focus({ preventScroll: true });
});

compactLayout.addEventListener("change", syncSidebar);
sidebarToggle.addEventListener("click", () => {
  if (compactLayout.matches) {
    mobileSidebar.showModal();
  } else {
    desktopSidebar.hidden = !desktopSidebar.hidden;
  }
  syncSidebar();
});
byId("sidebar-close").addEventListener("click", () => mobileSidebar.close());
mobileSidebar.addEventListener("close", syncSidebar);
mobileSidebar.addEventListener("click", (event) => {
  if (event.target === mobileSidebar) mobileSidebar.close();
});

for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    const message = byId("message");
    message.value = button.dataset.prompt;
    message.focus();
    syncControls();
  });
}
byId("message").addEventListener("input", syncControls);
byId("message-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const message = byId("message").value.trim();
  if (message) sendTurn("messages", { message });
});
byId("refresh").addEventListener("click", () => run("正在读取最新状态…", restore));
byId("new-conversation").addEventListener("click", () => {
  mobileSidebar.close();
  return run("正在创建会话…", async () => {
    await createConversation();
    byId("message").value = "";
  });
});
byId("retry-message").addEventListener("click", () => showAndSubmitTurn(view.saved.pendingMessage));
byId("confirm").addEventListener("click", confirmProposal);
byId("cancel").addEventListener("click", () => run("正在取消方案…", async () => {
  const proposalId = view.conversation.proposal.proposal_id;
  view.conversationUnavailable = true;
  let result;
  try {
    result = await api(`/proposals/${encodeURIComponent(proposalId)}/cancel`, { method: "POST" });
  } catch (error) {
    if (error.status !== 401) await loadConversation();
    throw error;
  }
  await loadConversation();
  return result.message;
}));
byId("check-submission").addEventListener("click", () => run("正在查询原方案的提交结果…", async () => {
  await lookupSubmission();
  await loadConversation();
  await loadTickets();
}));
byId("submitted-ticket").addEventListener("click", () => openTicket(view.submission.ticketId));
window.addEventListener("storage", (event) => {
  if (event.key === loginSignal) window.location.reload();
});
window.addEventListener("pageshow", (event) => {
  if (event.persisted) window.location.reload();
});
syncSidebar();
run("正在读取演示账号…", restore);
