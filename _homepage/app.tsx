import { animate, stagger } from "motion";
import { createRoot } from "react-dom/client";
import { useState, useEffect } from "react";

import Folder from "./folder-component";
import { GridReveal } from "./grid-reveal";

import GitHubActivity from "./calendar";
const root = (id) => createRoot(document.getElementById(id));
function start() {
  const rows = [...document.querySelectorAll("#work li")];
  const sections = rows.map((r) => ({
    label: r.querySelector("h3").textContent,
  }));
  const archive = root("archive"),
    folder = root("folder");
  const figure = document.querySelector("#work");
  let open = false,
    cache = [];
  function toggle(visible) {
    open = visible;
    figure.classList.toggle("show-grid", open);

    if (open && !cache.length) cache = sections.map((_, i) => preview(i));
    archive.render(
      open
        ? sections.map(({ label }, i) => (
            <button
              key={label}
              onClick={() => {
                toggle(false);
                rows[i].querySelector("a").focus();
              }}
            >
              <GridReveal aspect={1.6} src={cache[i]} />
              <span>{label}</span>
            </button>
          ))
        : null,
    );
    folder.render(
      <Folder
        size="sm"
        color="blue"
        role="button"
        tabIndex={0}
        aria-expanded={open}
        aria-label={open ? "Close project previews" : "Show project previews"}
        onClick={() => toggle(!open)}
        onKeyDown={(e) => {
          if (["Enter", " "].includes(e.key)) {
            e.preventDefault();
            toggle(!open);
          }
        }}
      />,
    );
  }
  toggle(false);
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && open) {
      toggle(false);
      document.querySelector("[data-slot=folder]").focus();
    }
  });
  addEventListener("hashchange", () => toggle(false));
}

const calendar = root("activity");
function show(days) {
  const first = days.findIndex(
    (d) => new Date(d.date + "T00:00:00Z").getUTCDay() === 0,
  );
  let data = days.slice(Math.max(first, 0));
  if (!data.length) return;
  const weeks = innerWidth < 365 ? 26 : 30;
  data = data.slice(Math.max(0, Math.ceil(data.length / 7) - weeks) * 7);
  const fmt = (d) =>
    new Date(d.date + "T00:00:00Z").toLocaleDateString("en-US", {
      timeZone: "UTC",
      month: "short",
      year: "numeric",
    });
  calendar.render(
    <GitHubActivity
      contributions={data}
      label={fmt(data[0]) + " – " + fmt(data.at(-1))}
      accent="#183ee2"
      months={12}
      cellSize={9}
    />,
  );
}
async function activity() {
  const local = await fetch("assets/home/activity.json").then((r) => r.json());
  let recent = local.contributions;
  show(recent);
  matchMedia("(max-width:364px)").addEventListener("change", () =>
    show(recent),
  );
  try {
    const r = await fetch(
      "https://github-contributions-api.jogruber.de/v4/erikqu?y=last",
    );
    if (r.ok) {
      const json = await r.json();
      if (json.contributions?.length) {
        recent = json.contributions;
        show(recent);
      }
    }
  } catch {}
}
activity();
import AnimatedCounter from "./animated-counter";
function Clock() {
  const [date, set] = useState(new Date());
  useEffect(() => {
    const id = setInterval(() => set(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <>
      {date
        .toLocaleTimeString("en-GB", {
          timeZone: "America/Los_Angeles",
          hour12: false,
        })
        .split(":")
        .map((n, i) => (
          <span key={i}>
            {i > 0 ? ":" : ""}
            <AnimatedCounter padStart={2} duration={0.42} value={Number(n)} />
          </span>
        ))}
    </>
  );
}
createRoot(document.querySelector("#clock")).render(<Clock />);

const sheet = new Image();
sheet.src = "assets/home/watercolor.png";
sheet.decode().then(start);
function preview(index) {
  if (index === 0) return "assets/home/pyramid.png";
  const frame = document.createElement("canvas");
  frame.width = 640;
  frame.height = 400;
  const ctx = frame.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, 640, 400);
  const w = sheet.naturalWidth / 2;
  const h = sheet.naturalHeight / 2;
  ctx.drawImage(
    sheet,
    (index % 2) * w,
    Math.floor(index / 2) * h,
    w,
    h,
    140,
    20,
    360,
    360,
  );
  return frame.toDataURL();
}

let pending = false;
function progress() {
  pending = false;
  const end = document.documentElement.scrollHeight - innerHeight;
  const range = Math.min(end * 0.55, innerHeight * 0.43);
  const t =
    range > 0 ? Math.min(1, Math.max(0, 1 - (end - scrollY) / range)) : 1;
  document.body.style.setProperty("--sunset", t * t * (3 - 2 * t));
}
function schedule() {
  if (!pending) requestAnimationFrame(progress);
  pending = true;
}
addEventListener("scroll", schedule, { passive: true });
addEventListener("resize", schedule);
new ResizeObserver(schedule).observe(document.body);
progress();

// Keep the original headings and paragraphs available without JavaScript.
const mobile = matchMedia("(max-width: 760px)");
const bioSections = document.querySelectorAll("#background, #college");
function layoutBio() {
  for (const section of bioSections) {
    const details = section.querySelector("details");
    if (mobile.matches && !details) {
      const accordion = document.createElement("details");
      accordion.name = "biography";
      const summary = document.createElement("summary");
      summary.append(section.querySelector("h2"));
      accordion.append(summary, ...section.querySelectorAll("p"));
      section.append(accordion);
    } else if (!mobile.matches && details) {
      section.replaceChildren(
        details.querySelector("h2"),
        ...details.querySelectorAll("p"),
      );
    }
  }
}
layoutBio();
mobile.addEventListener("change", layoutBio);

// The card enters in CSS while this bundle loads. Skip replay on slow loads.
if (
  !matchMedia("(prefers-reduced-motion: reduce)").matches &&
  performance.now() < 1700
) {
  const ease = [0.22, 1, 0.36, 1] as const;
  function reveal(selector: string, delay: number, gap = 0, distance = 12) {
    animate(
      selector,
      {
        opacity: [0, 1],
        transform: ["translateY(" + distance + "px)", "none"],
      },
      { duration: 0.56, ease, delay: stagger(gap, { startDelay: delay }) },
    );
  }
  reveal("#intro h1", 0.02, 0, 16);
  reveal(".links > *", 0.11, 0.045, 7);
  reveal("#intro p", 0.24);
  reveal("#activity", 0.15);
  reveal(".work-head", 0.31);
  reveal(".entry-list > li", 0.37, 0.085, 15);
  animate(
    ".ink",
    {
      opacity: [0, 1],
      clipPath: ["inset(0% 100% 0% 0%)", "inset(0% 0% 0% 0%)"],
    },
    { duration: 0.55, ease, delay: stagger(0.085, { startDelay: 0.44 }) },
  );
  reveal("#background, #college", 0.68, 0.07);
}
