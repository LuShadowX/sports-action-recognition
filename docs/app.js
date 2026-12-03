"use strict";
const $ = (selector) => document.querySelector(selector);
const cap = (word) => word[0].toUpperCase() + word.slice(1);
const pct = (value) => (100 * value).toFixed(1) + "%";
const actions = Object.keys(facts.groups);
const paths = {
  github:
    '<path d="M9 19c-5 1-5-2-7-2m14 5v-4c0-1 0-2-1-2 4-.5 6-2 6-6 0-2-1-3-2-4 0-1 0-2-.3-3-2 0-3 1-4 2-2-.6-4-.6-6 0-1-1-3-2-4-2-.6 1-.7 3-.3 4-1 1-1.4 2-1.4 3 0 4 2 6 6 6-1 1-1 2-1 3v3"/>',
  play: '<path d="m7 4 13 8-13 8z" fill="currentColor" stroke="none"/>',
  focus:
    '<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/><circle cx="12" cy="12" r="3"/>',
  target:
    '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  activity: '<path d="M2 13h4l3-8 5 14 3-9 2 3h3"/>',
  film: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16m10-16v16M3 9h4m-4 6h4m10-6h4m-4 6h4"/>',
  speed:
    '<path d="M4 18a9 9 0 1 1 16 0zm8-5 5-5"/><circle cx="12" cy="14" r="1"/>',
  file: '<path d="M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6"/>',
  layers: '<path d="m2 8 10-5 10 5-10 5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  code: '<path d="m7 7-5 5 5 5m10-10 5 5-5 5m-4-14-3 18"/>',
};
function icon(key) {
  return (
    '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">' +
    paths[key] +
    "</svg>"
  );
}
document
  .querySelectorAll("[data-icon]")
  .forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
const cardList = $("#cards");
clips.forEach((clip, index) => {
  const card = document.createElement("button");
  const cardLabel =
    clip.cardLabel || clip.datasetClass.replace(/([a-z])([A-Z])/g, "$1 $2");
  card.className = "clipcard";
  card.setAttribute(
    "aria-label",
    "Play " + clip.sport + " and inspect its prediction",
  );
  card.innerHTML =
    '<span class="thumb"><img loading="lazy" src="' +
    (clip.thumbnail || clip.poster) +
    '" alt=""><span class="playcircle">' +
    icon("play") +
    '</span><span class="timing">0:' +
    String(Math.round(clip.duration)).padStart(2, "0") +
    "</span></span><strong>" +
    clip.sport +
    '</strong><span class="cardmeta">' +
    cardLabel +
    "</span>";
  card.onclick = () => showClip(index);
  cardList.append(card);
});
const viewer = $("#viewer");
function dialog(tag, title, content) {
  $("#dialogcontent video")?.pause();
  $("#dialogtag").textContent = tag;
  $("#dialogtitle").textContent = title;
  $("#dialogcontent").innerHTML = content;
  if (!viewer.open) viewer.showModal();
  viewer.scrollTop = 0;
}
function playVideo(file, poster, label) {
  return (
    '<video controls playsinline preload="metadata" aria-label="' +
    label +
    '" poster="' +
    poster +
    '" src="' +
    file +
    '">Your browser cannot play this video.</video>'
  );
}
function bars(values) {
  return Object.entries(values)
    .map(
      ([key, value]) =>
        '<div class="prob"><span>' +
        cap(key) +
        '</span><div class="rail"><i style="width:' +
        100 * value +
        '%"></i></div><b>' +
        pct(value) +
        "</b></div>",
    )
    .join("");
}
function testClipContent(c) {
  const peak = c.attention.indexOf(Math.max(...c.attention));
  return (
    '<div class="playergrid"><div>' +
      playVideo(c.video, c.poster, c.sport + " sample") +
      '<div class="sourcecaption">' +
      c.clip +
      ' · <a href="' +
      c.source +
      '">UCF101</a></div></div><div class="playerinfo"><span class="eyebrow">Recorded model output</span><h3>' +
      cap(c.prediction) +
      " · " +
      pct(c.confidence) +
      "</h3><p>" +
      c.description +
      " The dataset class <b>" +
      c.datasetClass +
      "</b> maps to <b>" +
      c.action +
      "</b>.</p>" +
      bars(c.probabilities) +
      "<p>Scores come from the released ResNet-50 checkpoint run on this clip.</p></div></div>" +
      '<div class="filmstrip"><b>The 16 frames the model saw</b><img src="' +
      c.filmstrip +
      '" alt="The sixteen sampled crops arranged in time order"><p>Frame ' +
      (peak + 1) +
      " received the largest attention weight (" +
      pct(c.attention[peak]) +
      ") when the model combined the sequence.</p></div>"
  );
}
function trackingClipContent(clip) {
  return (
    '<div class="playergrid trackingclip"><div>' +
    playVideo(clip.video, clip.poster, "Tennis serve with player IDs and recorded action scores") +
    '<div class="sourcecaption">Footage from <a href="' +
    clip.source +
    '">Mixkit</a></div></div>' +
    "<p>Watch P1 serve while the boxes follow both players. The score panel describes the recent video frames.</p></div>"
  );
}
function showClip(index) {
  const c = clips[index];
  dialog(
    c.tracking ? "Action recognition and player tracking" : "UCF101 / test split 1",
    c.sport,
    (c.tracking ? trackingClipContent(c) : testClipContent(c)) +
      '<div class="dialogfoot"><button class="plainbtn" id="prev">Previous clip</button><span>' +
      (index + 1) +
      " / " +
      clips.length +
      '</span><button class="plainbtn" id="next">Next clip</button></div>',
  );
  $("#prev").onclick = () =>
    showClip((index - 1 + clips.length) % clips.length);
  $("#next").onclick = () => showClip((index + 1) % clips.length);
  $("#dialogcontent video")
    .play()
    .catch(() => {});
}
function showTracking() {
  const a = facts.aerial;
  dialog(
    "Court tracking / recorded match footage",
    "Aerial tennis analysis",
    '<div class="playergrid"><div>' +
      playVideo(
        "assets/aerial.mp4",
        "assets/aerial.jpg",
        "Aerial tennis with tracking overlays",
      ) +
      '<div class="sourcecaption"><a href="https://github.com/LuShadowX/sports-action-recognition/releases/tag/v1.0">Project release v1.0</a> · Mixkit match footage · 442 frames</div></div><div class="playerinfo"><span class="eyebrow">Whole-clip prediction</span><h3>Serving · ' +
      pct(a.clip_prediction.confidence) +
      "</h3>" +
      bars(a.clip_prediction.probs) +
      "<p>Watch the player IDs and minimap. The frame overlay updates as the streaming recogniser builds its window. These bars summarise the entire clip.</p></div></div>" +
      '<div class="trackingmore"><div><h3>Where the players moved</h3><p>The detector locates people, the tracker assigns IDs, and four calibrated corners map positions to court zones.</p><label for="trackid">Inspect a track </label><select id="trackid">' +
      Object.keys(a.players)
        .map((id) => '<option value="' + id + '">Track ' + id + "</option>")
        .join("") +
      '</select><p id="trackstats" aria-live="polite"></p></div><img src="assets/heatmap.png" alt="Project heatmap of tracked player positions on the calibrated aerial tennis court"></div>',
  );
  function track() {
    const t = a.players[$("#trackid").value];
    $("#trackstats").textContent =
      t.distance_m +
      " m covered in " +
      t.time_on_screen_s +
      " s on screen. Average speed " +
      t.avg_speed_m_per_s +
      " m/s. Most time spent in " +
      t.dominant_zone.toLowerCase() +
      ".";
  }
  $("#trackid").onchange = track;
  track();
  $("#dialogcontent video")
    .play()
    .catch(() => {});
}
$("#demo").onclick = showTracking;
$("#demo2").onclick = showTracking;
$("#close").onclick = () => viewer.close();
viewer.addEventListener("close", () => {
  $("#dialogcontent video")?.pause();
  $("#dialogcontent").replaceChildren();
});
viewer.addEventListener("click", (e) => {
  const b = viewer.getBoundingClientRect();
  if (
    e.target === viewer &&
    (e.clientX < b.left ||
      e.clientX > b.right ||
      e.clientY < b.top ||
      e.clientY > b.bottom)
  )
    viewer.close();
});
function renderHistory(key) {
  const entries = facts.history,
    acc = key === "acc";
  const max = acc
    ? 1
    : Math.ceil(
        Math.max(...entries.map((e) => Math.max(e.train_loss, e.val_loss))) * 2,
      ) / 2;
  const ticks = acc
    ? [0, 0.25, 0.5, 0.75, 1]
    : [0, max / 3, (2 * max) / 3, max];
  const x = (i) => 44 + (i * 421) / (entries.length - 1),
    y = (v) => 163 - (v * 140) / max;
  const grid = ticks
    .map(
      (v) =>
        '<path d="M44 ' +
        y(v) +
        'h421" stroke="#dce0ec"/><text x="35" y="' +
        (y(v) + 4) +
        '" text-anchor="end">' +
        (acc ? Math.round(v * 100) + "%" : v.toFixed(1)) +
        "</text>",
    )
    .join("");
  const xlabels = entries
    .map(
      (e, i) =>
        '<text x="' +
        x(i) +
        '" y="184" text-anchor="middle">' +
        e.epoch +
        "</text>",
    )
    .join("");
  function series(prefix, colour) {
    const values = entries.map((e) => e[prefix + "_" + key]);
    return (
      '<polyline fill="none" stroke="' +
      colour +
      '" stroke-width="3" points="' +
      values.map((v, i) => x(i) + "," + y(v)).join(" ") +
      '"/>' +
      values
        .map(
          (v, i) =>
            '<circle cx="' +
            x(i) +
            '" cy="' +
            y(v) +
            '" r="3" fill="' +
            colour +
            '"><title>Epoch ' +
            entries[i].epoch +
            ", " +
            prefix +
            " " +
            (acc ? pct(v) : v.toFixed(3)) +
            "</title></circle>",
        )
        .join("")
    );
  }
  $("#linechart").innerHTML =
    '<svg class="graph" role="img" aria-label="Training and validation ' +
    (acc ? "accuracy" : "loss") +
    ' over ten epochs" viewBox="0 0 490 211">' +
    grid +
    xlabels +
    series("train", "#7652ad") +
    series("val", "#137669") +
    '<text x="255" y="207" text-anchor="middle">Epoch</text></svg>';
  $("#chartnote").textContent = acc
    ? "Validation accuracy first peaked at 97.7% in epoch 5. This checkpoint was selected for testing."
    : "Loss measures prediction error. Training used augmentation and mixup, so its loss follows a different path from validation loss.";
  document
    .querySelectorAll("#historySwitch button")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.key === key)),
    );
}
$("#historySwitch").onclick = (e) => {
  if (e.target.dataset.key) renderHistory(e.target.dataset.key);
};
renderHistory("acc");
const matrix = facts.metrics.confusion_matrix;
$("#matrix").className = "matrix";
$("#matrix").innerHTML =
  '<b aria-hidden="true"></b>' +
  actions.map((a) => "<b>" + cap(a) + "</b>").join("") +
  matrix
    .map(
      (row, r) =>
        "<b>" +
        cap(actions[r]) +
        "</b>" +
        row
          .map(
            (v, c) =>
              '<button data-r="' +
              r +
              '" data-c="' +
              c +
              '" style="background:' +
              (v > 60 ? "#585080" : v > 0 ? "#d4c9e9" : "#eeedf6") +
              ";color:" +
              (v > 60 ? "#fff" : "#26283f") +
              '" aria-label="' +
              actions[r] +
              " predicted as " +
              actions[c] +
              ", " +
              v +
              ' clips">' +
              v +
              "</button>",
          )
          .join(""),
    )
    .join("");
function selectCell(b) {
  const r = Number(b.dataset.r),
    c = Number(b.dataset.c);
  document.querySelectorAll("#matrix button").forEach((el) => {
    el.classList.toggle("selected", el === b);
    el.setAttribute("aria-pressed", String(el === b));
  });
  $("#matrixnote").textContent =
    matrix[r][c] +
    " of " +
    facts.metrics.per_class[actions[r]].support +
    " actual " +
    actions[r] +
    " clips were classified as " +
    actions[c] +
    ".";
}
$("#matrix").onclick = (e) => {
  if (e.target.matches("button")) selectCell(e.target);
};
selectCell($('#matrix button[data-r="0"][data-c="3"]'));
const models = {
  r50: "ResNet-50 + BiLSTM",
  "r18+r50": "ResNet-18 + ResNet-50 ensemble",
  r18_f24: "ResNet-18 · 24 frames",
  r34: "ResNet-34 + BiLSTM",
  r18: "ResNet-18 + BiLSTM",
};
$("#comparison tbody").innerHTML = facts.comparison
  .filter((m) => models[m.model])
  .map(
    (m) =>
      "<tr><td>" +
      models[m.model] +
      "</td><td>" +
      pct(m.val) +
      "</td><td>" +
      pct(m.test) +
      "</td><td>" +
      Math.round(m.fps).toLocaleString() +
      "</td></tr>",
  )
  .join("");
$("#groups").innerHTML = actions
  .map(
    (a, i) =>
      "<details " +
      (i === 0 ? "open" : "") +
      "><summary>" +
      cap(a) +
      "<span>" +
      facts.metrics.per_class[a].support +
      " clips ＋</span></summary><p>" +
      facts.groups[a].join(" · ") +
      "</p></details>",
  )
  .join("");
const escapeCode = (s) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
function selectCode(i) {
  const d = facts.code[i];
  $("#filename").textContent = d.path;
  $("#sourcecode").innerHTML = escapeCode(d.code).replace(
    /\b(def|return|if|else|elif|raise|None|self|torch)\b/g,
    '<span class="kw">$1</span>',
  );
  $("#codecaption").textContent = d.desc;
  $("#sourcelink").href =
    "https://github.com/LuShadowX/sports-action-recognition/blob/01dacedeba1b1d62bae43d47dbd1b471d8fa7761/" +
    d.path;
  document
    .querySelectorAll("#codetabs button")
    .forEach((el, n) => el.setAttribute("aria-pressed", String(i === n)));
}
$("#codetabs").innerHTML = facts.code
  .map((s, i) => '<button data-index="' + i + '">' + s.title + "</button>")
  .join("");
$("#codetabs").onclick = (e) => {
  if (e.target.matches("button")) selectCode(Number(e.target.dataset.index));
};
selectCode(0);
const navlinks = [...document.querySelectorAll("nav a")];
function navState() {
  const edge = document.querySelector("header").offsetHeight + 100;
  let active = navlinks[0];
  for (const l of navlinks) {
    if ($(l.hash).getBoundingClientRect().top < edge) active = l;
  }
  navlinks.forEach((l) => {
    l.classList.toggle("active", l === active);
    if (l === active) l.setAttribute("aria-current", "location");
    else l.removeAttribute("aria-current");
  });
}
window.addEventListener("scroll", navState, { passive: true });
navState();
