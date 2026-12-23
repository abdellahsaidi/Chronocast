"use strict";

const $ = (id) => document.getElementById(id);
const METRIQUES = ["ME", "MAE", "MSE", "RMSE", "MAPE"];
const COULEURS = ["#2456c4", "#d1495b", "#2a9d8f", "#e09f3e", "#7b4fb3", "#3d5a80",
  "#8a5a44", "#5f8f2f", "#c0507f", "#1b8ab0", "#6b7280", "#b23a1e"];

let jeu = null;          // jeu de données courant
let modeles = [];        // description du registre
const graphes = {};

const nombre = (v) => v === null || v === undefined ? "–"
  : v.toLocaleString("fr-FR", { maximumFractionDigits: 2 });

function element(balise, texte, classe) {
  const e = document.createElement(balise);
  if (texte !== undefined) e.textContent = texte;   // textContent : pas d'injection HTML
  if (classe) e.className = classe;
  return e;
}

function message(texte, erreur = false) {
  const zone = $("message");
  zone.textContent = texte;
  zone.hidden = !texte;
  zone.className = erreur ? "erreur" : "";
  clearTimeout(zone.minuteur);
  if (erreur) zone.minuteur = setTimeout(() => { zone.hidden = true; }, 8000);
}

async function api(url, options = {}) {
  const reponse = await fetch(url, options);
  const donnees = await reponse.json().catch(() => ({}));
  if (!reponse.ok) throw new Error(donnees.erreur || `Erreur ${reponse.status}`);
  return donnees;
}

const poster = (url, corps) => api(url, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(corps),
});

/** Désactive les boutons pendant le calcul et affiche les erreurs. */
async function executer(action, attente = "Calcul en cours…") {
  const boutons = document.querySelectorAll("button");
  boutons.forEach((b) => { b.disabled = true; });
  message(attente);
  try {
    await action();
    message("");
  } catch (e) {
    message(e.message === "Failed to fetch" ? "Serveur injoignable." : e.message, true);
  } finally {
    boutons.forEach((b) => { b.disabled = false; });
  }
}

function tracer(id, type, etiquettes, series, titreY) {
  if (graphes[id]) graphes[id].destroy();
  $(id).parentElement.classList.add("actif");
  graphes[id] = new Chart($(id), {
    type,
    data: { labels: etiquettes, datasets: series },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { filter: (i) => !i.text.startsWith("_"), boxWidth: 14 } } },
      scales: { y: { title: { display: !!titreY, text: titreY } }, x: { ticks: { maxTicksLimit: 14 } } },
    },
  });
}

function effacer(...ids) {
  ids.forEach((id) => {
    if ($(id).tagName === "CANVAS") {
      if (graphes[id]) graphes[id].destroy();
      $(id).parentElement.classList.remove("actif");
    } else $(id).replaceChildren();
  });
}

const ligne = (label, data, couleur, extra = {}) => ({
  label, data, borderColor: couleur, backgroundColor: couleur, borderWidth: 2,
  pointRadius: 0, tension: 0, ...extra,
});

function tableau(id, entetes, lignes) {
  const table = $(id);
  const tete = element("tr");
  entetes.forEach((t) => tete.append(element("th", t)));
  table.replaceChildren(tete, ...lignes.map((cellules) => {
    const tr = element("tr");
    cellules.forEach((c) => tr.append(c instanceof Node ? c : element("td", c)));
    return tr;
  }));
}

/* ---------- Données ---------- */
function afficherJeu(donnees) {
  jeu = donnees;
  $("resume").textContent = `${donnees.nom} — ${donnees.observations} observations, fréquence ` +
    `${donnees.frequence}, ${donnees.manquantes} valeur(s) manquante(s).`;
  tracer("g-donnees", "line", donnees.dates, [ligne("Valeur observée", donnees.valeurs, COULEURS[0])]);
  effacer("res-pretraitement", "res-prevision", "metriques", "g-prevision", "t-prevision",
    "t-comparaison", "g-scores", "g-test", "res-stabilite", "g-stabilite", "t-stabilite");
}

/* ---------- Modèles et paramètres ---------- */
const LIBELLES = {
  p: "p", d: "d", q: "q", P: "P saisonnier", D: "D saisonnier", Q: "Q saisonnier", periode: "Période saisonnière",
  fenetre: "Fenêtre", neurones: "Neurones", couches: "Couches", epoques: "Époques", taux: "Taux d'apprentissage",
  lot: "Taille de lot", differences: "Différenciation (0/1)", graine: "Graine", ordre: "Ordre",
};

const modeleCourant = () => modeles.find((m) => m.nom === $("modele").value);

function afficherParametres() {
  const m = modeleCourant();
  const zone = $("parametres");
  zone.replaceChildren();
  if (!m || !m.parametres.length) {
    zone.append(element("span", "Aucun paramètre à régler.", "note"));
    return;
  }
  m.parametres.forEach((p) => {
    const label = element("label", LIBELLES[p.nom] || p.nom);
    const champ = element("input");
    Object.assign(champ, { type: "number", min: p.min, max: p.max, name: p.nom,
      step: p.type === "entier" ? 1 : "any", value: p.defaut ?? "", placeholder: "auto" });
    label.append(champ);
    zone.append(label);
  });
}

function lireParametres() {
  const valeurs = {};
  $("parametres").querySelectorAll("input").forEach((c) => {
    if (c.value !== "") valeurs[c.name] = Number(c.value);
  });
  return valeurs;
}

function afficherModeles(liste) {
  modeles = liste;
  const remplir = (id, sous) => {
    const select = $(id), ancien = select.value;
    select.replaceChildren(...sous.map((m) => new Option(m.libelle, m.nom)));
    if (sous.some((m) => m.nom === ancien)) select.value = ancien;
  };
  remplir("modele", liste);
  remplir("modele-stabilite", liste.filter((m) => m.famille === "Réseau de neurones"));
  afficherParametres();

  $("choix").replaceChildren(...liste.map((m) => {
    const label = element("label");
    const case_ = element("input");
    Object.assign(case_, { type: "checkbox", value: m.nom, checked: true });
    label.append(case_, ` ${m.libelle}`);
    return label;
  }));

  $("liste-modeles").replaceChildren(...liste.map((m) => {
    const li = element("li", m.libelle);
    const bouton = element("button", "×");
    bouton.type = "button";
    bouton.setAttribute("aria-label", `Supprimer ${m.libelle}`);
    bouton.onclick = () => executer(async () => {
      afficherModeles((await api(`/api/modeles/${m.nom}`, { method: "DELETE" })).modeles);
    });
    li.append(bouton);
    return li;
  }));
}

/* ---------- Prévision et évaluation ---------- */
function corpsModele() {
  return { jeu: jeu.id, parametres: lireParametres(), taille_test: Number($("taille-test").value) };
}

function afficherPrevision(r, evaluation) {
  const n = jeu.dates.length;
  const futur = !evaluation;
  const dates = futur ? [...jeu.dates, ...r.dates] : jeu.dates;
  const debut = futur ? n : n - r.dates.length;
  const placer = (v) => v && [...Array(debut).fill(null), ...v];
  const series = [ligne("Observé", jeu.valeurs, COULEURS[0])];
  if (r.ic_inferieur) {
    const bande = { borderWidth: 0, backgroundColor: "#d1495b30" };
    series.push(ligne("_bas", placer(r.ic_inferieur), "#d1495b30", bande));
    series.push(ligne("Intervalle de confiance 95 %", placer(r.ic_superieur), "#d1495b30", { ...bande, fill: "-1" }));
  }
  series.push(ligne(`Prévision ${r.libelle}`, placer(r.previsions), COULEURS[1], { borderDash: [6, 3] }));
  tracer("g-prevision", "line", dates, series);

  const notes = [evaluation ? "Évaluation sur la période de test." : "Prévision au-delà de la dernière observation."];
  if (!r.ic_inferieur) notes.push("Ce modèle ne fournit pas d'intervalle de confiance.");
  if (r.converge === false) notes.push("Attention : l'optimisation n'a pas convergé, interpréter avec prudence.");
  $("res-prevision").textContent = notes.join(" ");

  $("metriques").replaceChildren(...(evaluation ? METRIQUES.map((m) => {
    const carte = element("div", m === "MAPE" ? "MAPE (%)" : m);
    carte.append(element("strong", nombre(r.metriques[m])));
    return carte;
  }) : []));

  const entetes = ["Date", "Prévision"];
  if (evaluation) entetes.push("Réel");
  if (r.ic_inferieur) entetes.push("IC 95 % bas", "IC 95 % haut");
  tableau("t-prevision", entetes, r.dates.map((d, i) => {
    const l = [d, nombre(r.previsions[i])];
    if (evaluation) l.push(nombre(r.reel[i]));
    if (r.ic_inferieur) l.push(nombre(r.ic_inferieur[i]), nombre(r.ic_superieur[i]));
    return l;
  }));
}

/* ---------- Comparaison ---------- */
function afficherComparaison(r) {
  tableau("t-comparaison", ["Rang", "Modèle", ...METRIQUES.map((m) => m === "MAPE" ? "MAPE (%)" : m), "Durée (s)"],
    r.resultats.map((x) => {
      if (x.erreur) {
        const cellule = element("td", x.erreur, "erreur");
        cellule.colSpan = METRIQUES.length + 1;
        return ["–", x.libelle, cellule];
      }
      return [String(x.rang ?? "–"), x.libelle, ...METRIQUES.map((m) => nombre(x.metriques[m])), nombre(x.duree)];
    }));
  $("t-comparaison").querySelectorAll("tr")[1]?.classList.toggle("meilleur", r.resultats[0].rang === 1);

  const reussis = r.resultats.filter((x) => !x.erreur && x.metriques[r.critere] !== null);
  const critere = r.critere === "ME" ? "|ME|" : r.critere;
  tracer("g-scores", "bar", reussis.map((x) => x.libelle), [{
    label: `${critere} (plus petit = meilleur)`,
    data: reussis.map((x) => Math.abs(x.metriques[r.critere])),
    backgroundColor: COULEURS[0],
  }]);
  // Les courbes des trois meilleurs modèles sont visibles ; la légende permet d'afficher les autres.
  tracer("g-test", "line", r.dates, [
    ligne("Réel", r.reel, "#111111", { borderWidth: 3 }),
    ...reussis.map((x, i) => ligne(x.libelle, x.previsions, COULEURS[i % COULEURS.length], { hidden: i > 2 })),
  ]);
}

/* ---------- Stabilité ---------- */
function afficherStabilite(r) {
  $("res-stabilite").textContent = `RMSE moyenne ${nombre(r.statistiques.RMSE.moyenne)}, écart-type ` +
    `${nombre(r.statistiques.RMSE.ecart_type)}, coefficient de variation ${nombre(r.coefficient_variation)} % ` +
    "(plus il est faible, plus le modèle est stable).";
  tracer("g-stabilite", "line", r.dates, [
    ligne("Réel", r.reel, "#111111", { borderWidth: 3 }),
    ...r.essais.map((e, i) => ligne(`Graine ${e.graine}`, e.previsions, COULEURS[i % COULEURS.length])),
  ]);
  tableau("t-stabilite", ["Graine", ...METRIQUES], [
    ...r.essais.map((e) => [String(e.graine), ...METRIQUES.map((m) => nombre(e.metriques[m]))]),
    ...[["Moyenne", "moyenne"], ["Écart-type", "ecart_type"]].map(([nom, cle]) =>
      [nom, ...METRIQUES.map((m) => nombre(r.statistiques[m]?.[cle]))]),
  ]);
}

/* ---------- Événements ---------- */
$("form-import").onsubmit = (e) => {
  e.preventDefault();
  executer(async () => afficherJeu(await api("/api/import", { method: "POST", body: new FormData(e.target) })), "Import…");
};
$("btn-exemple").onclick = () => executer(async () => afficherJeu(await api("/api/donnees")));

$("btn-pretraitement").onclick = () => executer(async () => {
  const r = await poster("/api/pretraitement", {
    jeu: jeu.id, taille_test: Number($("taille-test").value), fenetre: Number($("fenetre").value),
  });
  $("res-pretraitement").textContent =
    `Apprentissage : ${r.apprentissage.taille} obs. (${r.apprentissage.debut} → ${r.apprentissage.fin}). ` +
    `Test : ${r.test.taille} obs. (${r.test.debut} → ${r.test.fin}). ` +
    `Min-Max appris sur l'apprentissage : min ${nombre(r.normalisation.min)}, max ${nombre(r.normalisation.max)}. ` +
    `${r.fenetres.nombre} fenêtres glissantes de taille ${r.fenetres.taille}.`;
});

$("modele").onchange = afficherParametres;

$("btn-prevoir").onclick = () => executer(async () => {
  const r = await poster(`/api/prevision/${$("modele").value}`, { ...corpsModele(), horizon: Number($("horizon").value) });
  afficherPrevision(r, false);
});
$("btn-evaluer").onclick = () => executer(async () => {
  afficherPrevision(await poster(`/api/evaluation/${$("modele").value}`, corpsModele()), true);
});

$("btn-comparer").onclick = () => executer(async () => {
  const noms = [...$("choix").querySelectorAll("input:checked")].map((c) => c.value);
  const courant = $("modele").value;
  afficherComparaison(await poster("/api/comparaison", {
    jeu: jeu.id, modeles: noms, taille_test: Number($("taille-test").value), critere: $("critere").value,
    parametres: courant ? { [courant]: lireParametres() } : {},
  }));
}, "Entraînement et comparaison des modèles…");

$("btn-stabilite").onclick = () => executer(async () => {
  const nom = $("modele-stabilite").value;
  if (!nom) throw new Error("Aucun réseau de neurones dans le registre.");
  const graines = $("graines").value.split(",").map((g) => g.trim()).filter(Boolean).map(Number);
  afficherStabilite(await poster("/api/stabilite", {
    jeu: jeu.id, modele: nom, graines, taille_test: Number($("taille-test").value),
    parametres: nom === $("modele").value ? lireParametres() : {},
  }));
}, "Entraînement avec plusieurs graines…");

$("form-modele").onsubmit = (e) => {
  e.preventDefault();
  executer(async () => {
    const f = new FormData(e.target);
    let parametres;
    try { parametres = JSON.parse(f.get("parametres") || "{}"); }
    catch { throw new Error("Paramètres : JSON invalide."); }
    const r = await poster("/api/modeles", { nom: f.get("nom"), base: f.get("base"), parametres });
    afficherModeles(r.modeles);
    e.target.reset();
  });
};
$("btn-reinit").onclick = () => executer(async () => {
  afficherModeles((await api("/api/modeles/reinitialiser", { method: "POST" })).modeles);
});

executer(async () => {
  const r = await api("/api/modeles");
  $("base").replaceChildren(...r.bases.map((b) => new Option(b, b)));
  afficherModeles(r.modeles);
  afficherJeu(await api("/api/donnees"));
}, "Chargement…");
