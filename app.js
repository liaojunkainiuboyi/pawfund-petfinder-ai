/**
 * PawFund for PetFinder.my — Option C Consumer Adoption & Shelter Triage Engine
 * 100% Client-Side Static ML (36-tree LightGBM + Platt + Exact Saabas SHAP),
 * Bilingual EN/BM Listing Coach, Real-Photo HTML5 Canvas Photo Lab,
 * Dual-Persona Donor/Rescuer Workspace, Shelter Batch Queue, and $0.00/mo Economics.
 *
 * Zero backend calls. Zero external CDNs/fonts. Zero live scraping. Zero fake drawings.
 */

(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.PawFundApp = api;
    if (typeof document !== "undefined") {
      document.addEventListener("DOMContentLoaded", () => api.initBrowserApp());
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // =========================================================================
  // 1. PURE CLIENT-SIDE ML ENGINE (EXACT 1:1 PARITY WITH PYTHON LIGHTGBM)
  // =========================================================================

  function sigmoid(z) {
    const clamped = Math.max(-35, Math.min(35, z));
    return 1.0 / (1.0 + Math.exp(-clamped));
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function extractAdoptionFeatures(pet, priors) {
    const petType = Number(pet.Type ?? 1);
    const age = clamp(Number(pet.Age ?? 6), 0, 240);
    const breed1 = Math.trunc(Number(pet.Breed1 ?? 307));
    const breed2 = Math.trunc(Number(pet.Breed2 ?? 0));
    const gender = Number(pet.Gender ?? 1);

    let numColors;
    if (pet.ColorCount !== undefined && pet.ColorCount !== null && pet.ColorCount !== "") {
      numColors = clamp(Number(pet.ColorCount), 1, 3);
    } else {
      const c1 = Number(pet.Color1 ?? 1);
      const c2 = Number(pet.Color2 ?? 0);
      const c3 = Number(pet.Color3 ?? 0);
      numColors = (c1 !== 0 ? 1 : 0) + (c2 !== 0 ? 1 : 0) + (c3 !== 0 ? 1 : 0);
      if (numColors === 0) numColors = 1;
    }

    const matSize = Number(pet.MaturitySize ?? 2);
    const fur = Number(pet.FurLength ?? 1);
    const vacc = Number(pet.Vaccinated ?? 2);
    const deworm = Number(pet.Dewormed ?? 2);
    const steril = Number(pet.Sterilized ?? 2);
    const health = Number(pet.Health ?? 1);
    const qty = clamp(Number(pet.Quantity ?? 1), 1, 20);
    const fee = clamp(Number(pet.Fee ?? 0), 0, 3000);
    const state = Math.trunc(Number(pet.State ?? 41326));
    const photo = clamp(Number(pet.PhotoAmt ?? 1), 0, 30);
    const video = clamp(Number(pet.VideoAmt ?? 0), 0, 10);

    const rawName = String(pet.Name ?? "").trim();
    const lowName = rawName.toLowerCase();
    const hasName =
      rawName.length >= 2 && !["no name", "unnamed", "none", "nan"].includes(lowName) ? 1.0 : 0.0;

    const desc = String(pet.Description ?? "");
    const descChar = desc.length;
    const descWords = desc.trim() ? desc.trim().split(/\s+/).length : 0;
    const descExcl = (desc.match(/[!?]/g) || []).length;

    const gPrior = Number(priors.global_long_stay_prior ?? 0.49);
    const bPriorMap = priors.breed1_long_stay_prior || {};
    const sPriorMap = priors.state_long_stay_prior || {};
    const b1Prior = bPriorMap[String(breed1)] !== undefined ? Number(bPriorMap[String(breed1)]) : gPrior;
    const stPrior = sPriorMap[String(state)] !== undefined ? Number(sPriorMap[String(state)]) : gPrior;

    return {
      is_dog: petType === 1 ? 1.0 : 0.0,
      age_months: age,
      age_log1p: Math.log1p(age),
      is_baby: age <= 3 ? 1.0 : 0.0,
      is_adult_trap: age >= 7 && age <= 36 ? 1.0 : 0.0,
      is_senior: age >= 60 ? 1.0 : 0.0,
      is_mixed_breed: breed1 === 307 || breed2 !== 0 ? 1.0 : 0.0,
      has_second_breed: breed2 !== 0 ? 1.0 : 0.0,
      gender_male: gender === 1 ? 1.0 : 0.0,
      gender_female: gender === 2 ? 1.0 : 0.0,
      num_colors: numColors,
      maturity_size: matSize,
      fur_length: fur,
      vaccinated_yes: vacc === 1 ? 1.0 : 0.0,
      dewormed_yes: deworm === 1 ? 1.0 : 0.0,
      sterilized_yes: steril === 1 ? 1.0 : 0.0,
      med_done_cnt: (vacc === 1 ? 1 : 0) + (deworm === 1 ? 1 : 0) + (steril === 1 ? 1 : 0),
      med_unknown_cnt: (vacc === 3 ? 1 : 0) + (deworm === 3 ? 1 : 0) + (steril === 3 ? 1 : 0),
      health_issue: health > 1 ? 1.0 : 0.0,
      quantity: qty,
      fee_rm: fee,
      fee_log1p: Math.log1p(fee),
      is_free: fee === 0 ? 1.0 : 0.0,
      photo_amt: photo,
      photo_log1p: Math.log1p(photo),
      has_photo: photo > 0 ? 1.0 : 0.0,
      video_amt: video,
      has_name: hasName,
      desc_char_len: descChar,
      desc_word_cnt: descWords,
      desc_exclam_cnt: descExcl,
      breed1_long_stay_prior: b1Prior,
      state_long_stay_prior: stPrior,
    };
  }

  function evalCompactLgbmSaabas(modelJson, featureRow) {
    const names = modelJson.feature_names;
    const x = new Float64Array(names.length);
    for (let i = 0; i < names.length; i++) {
      const val = featureRow[names[i]];
      x[i] = val === undefined || val === null ? NaN : Number(val);
    }

    const contribs = new Float64Array(names.length);
    let rawSum = 0.0;
    let baseRaw = 0.0;
    const trees = modelJson.trees;

    for (let ti = 0; ti < trees.length; ti++) {
      const tr = trees[ti];
      const f = tr.f;
      const t = tr.t;
      const l = tr.l;
      const r = tr.r;
      const d = tr.d;
      const v = tr.v;
      const nv = tr.nv;

      baseRaw += nv[0];
      let node = 0;
      while (f[node] !== -1) {
        const fi = f[node];
        const xv = x[fi];
        let nxt;
        if (Number.isNaN(xv)) {
          nxt = d[node] === 1 ? l[node] : r[node];
        } else if (xv <= t[node]) {
          nxt = l[node];
        } else {
          nxt = r[node];
        }
        contribs[fi] += nv[nxt] - nv[node];
        node = nxt;
      }
      rawSum += v[node];
    }

    const platt = modelJson.platt;
    let calMargin = rawSum;
    let baseCal = baseRaw;
    const a = platt ? Number(platt.a) : 1.0;
    const b = platt ? Number(platt.b) : 0.0;
    if (platt) {
      calMargin = a * rawSum + b;
      baseCal = a * baseRaw + b;
      for (let i = 0; i < contribs.length; i++) {
        contribs[i] *= a;
      }
    }

    const isBin = modelJson.objective === "binary";
    const pred = isBin ? sigmoid(calMargin) : calMargin;
    const baseProb = isBin ? sigmoid(baseCal) : baseCal;

    const featureContribsLogit = {};
    const featureContribsPP = {};
    const deltaLogit = calMargin - baseCal;
    const deltaProb = pred - baseProb;
    const scaleToPP = Math.abs(deltaLogit) > 1e-8 ? (deltaProb / deltaLogit) * 100.0 : 0.0;

    for (let i = 0; i < names.length; i++) {
      featureContribsLogit[names[i]] = contribs[i];
      featureContribsPP[names[i]] = isBin ? contribs[i] * scaleToPP : contribs[i];
    }

    return {
      pred,
      rawMargin: rawSum,
      calMargin,
      baseCal,
      baseProb,
      featureContribsLogit,
      featureContribsPP,
    };
  }

  function digitize(val, thresholds) {
    let cls = 0;
    for (let i = 0; i < thresholds.length; i++) {
      if (val >= thresholds[i]) cls = i + 1;
    }
    return cls;
  }

  function estimateWaitDays(pLongStay, pUnadopted, speedCont) {
    const pGt30 = clamp(pLongStay, 0.01, 0.99);
    const pGt100 = clamp(Math.min(pUnadopted, pGt30 * 0.95), 0.005, 0.96);
    const p31to90 = Math.max(0, pGt30 - pGt100);
    const pFast = Math.max(0, 1.0 - pGt30);
    const fastFrac = clamp((speedCont - 0.9) / 1.5, 0.0, 1.0);
    const fastMeanDays = 2.5 + fastFrac * 16.5;
    const expected = pFast * fastMeanDays + p31to90 * 60.0 + pGt100 * 135.0;
    return Math.round(clamp(expected, 1, 140));
  }

  function classifyUrgencyTier(pLongStay) {
    const pct = pLongStay * 100.0;
    if (pct >= 72) return "Critical";
    if (pct >= 56) return "High";
    if (pct >= 38) return "Moderate";
    return "Fast-Adopt";
  }

  function deriveCareMilestone(pet, optimalAskRm, weights) {
    if (pet.care_milestone && pet.care_milestone.rm) {
      return pet.care_milestone;
    }
    if (Number(pet.Age) >= 60) {
      return { rm: 100, en: "Senior Vet & Comfort Kit", bm: "Pemeriksaan Vet Warga Emas" };
    }
    if (Number(pet.Vaccinated) !== 1) {
      return { rm: 50, en: "Core Vaccine Booster", bm: "Vaksinasi Teras Lengkap" };
    }
    if (Number(pet.Dewormed) !== 1) {
      return { rm: 25, en: "Deworm & Flea Care Kit", bm: "Rawatan Kutu & Ubat Cacing" };
    }
    if (Number(pet.Sterilized) !== 1 && Number(pet.Age) >= 6) {
      return { rm: 200, en: "Spay / Neuter Surgery Fund", bm: "Dana Pembedahan Pemandulan" };
    }
    const milestones = (weights && weights.lookups && weights.lookups.malaysian_milestones) || [];
    let matched = milestones[0] || { rm: 15, en: "Nutritious Shelter Meals", bm: "Makanan Berkhasiat" };
    for (const ms of milestones) {
      if (ms.rm <= optimalAskRm + 15) matched = ms;
    }
    return matched;
  }

  function scorePetProfile(pet, weights, donorContext, photoScoreOverride) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const feats = extractAdoptionFeatures(pet, weights.priors);
    const lsEval = evalCompactLgbmSaabas(weights.models.model_a_long_stay, feats);
    const unEval = evalCompactLgbmSaabas(weights.models.model_a_unadopted, feats);
    const spEval = evalCompactLgbmSaabas(weights.models.model_a_adoption_speed, feats);

    const pLongStay = lsEval.pred;
    const pUnadopted = Math.min(unEval.pred, Math.min(0.98, pLongStay + 0.04));
    const speedCont = clamp(spEval.pred, 0.0, 4.0);
    const speedClass = digitize(speedCont, weights.models.model_a_ordinal_thresholds);
    const expectedDays = estimateWaitDays(pLongStay, pUnadopted, speedCont);
    const urgencyTier = classifyUrgencyTier(pLongStay);

    const meta = weights.lookups.feature_metadata || {};
    const groupMap = {};
    const rawList = [];
    for (const [featName, pp] of Object.entries(lsEval.featureContribsPP)) {
      const m = meta[featName] || { group: "Other", en: featName, bm: featName };
      rawList.push({
        key: featName,
        en: m.en,
        bm: m.bm,
        group: m.group,
        pp,
        value: feats[featName],
      });
      if (!groupMap[m.group]) groupMap[m.group] = { key: m.group, en: m.group, bm: m.group, pp: 0 };
      groupMap[m.group].pp += pp;
    }
    rawList.sort((a, b) => Math.abs(b.pp) - Math.abs(a.pp));
    const groupedList = Object.values(groupMap).sort((a, b) => Math.abs(b.pp) - Math.abs(a.pp));

    // Actionable Counterfactual Simulation
    const cfPet = Object.assign({}, pet);
    const cfActions = [];
    if (Number(pet.PhotoAmt ?? 0) < 5) {
      cfPet.PhotoAmt = 5;
      cfActions.push("Boost gallery to 5 clear photos");
    }
    if (feats.has_name < 0.5) {
      cfPet.Name = Number(pet.Type) === 2 ? "Manja" : "Buddy";
      cfActions.push("Give pet a memorable name");
    }
    if (feats.desc_word_cnt < 40) {
      cfPet.Description =
        String(pet.Description || "") +
        " Friendly, gentle shelter pet looking for a caring indoor family. Fully checked and ready for meet-and-greet! Sedia untuk rumah penyayang.";
      cfActions.push("Expand bio with warmth & home-fit details (40+ words)");
    }
    if (Number(pet.Fee ?? 0) > 80) {
      cfPet.Fee = 30;
      cfActions.push("Lower adoption fee to RM 30 (optional micro-donation instead)");
    }

    const cfFeats = extractAdoptionFeatures(cfPet, weights.priors);
    const cfLs = evalCompactLgbmSaabas(weights.models.model_a_long_stay, cfFeats);
    const cfUn = evalCompactLgbmSaabas(weights.models.model_a_unadopted, cfFeats);
    const cfSp = evalCompactLgbmSaabas(weights.models.model_a_adoption_speed, cfFeats);
    const cfDays = estimateWaitDays(cfLs.pred, cfUn.pred, cfSp.pred);

    // Model B: Micro-Sponsorship Ask Optimization across RM 10 / 25 / 50 / 100 / 200
    const dc = donorContext || {};
    const seg = clamp(Number(dc.donor_segment ?? 1), 0, 4);
    const prevDon =
      dc.prev_donations !== undefined
        ? Number(dc.prev_donations)
        : [0, 0, 2, 6, 3][Math.round(seg)];
    const sessViews = Number(dc.session_views ?? (2 + seg));
    const isMobile = Number(dc.is_mobile ?? 1);
    const isPayday = Number(dc.is_payday_week ?? 0);
    const photoQuality =
      photoScoreOverride !== undefined && photoScoreOverride !== null
        ? Number(photoScoreOverride)
        : clamp(38 + 7 * Math.log1p(feats.photo_amt), 15, 92);
    const needsMed = (Number(pet.Vaccinated) !== 1 ? 1 : 0) + (Number(pet.Sterilized) !== 1 ? 1 : 0);

    const tiers = weights.models.model_b_ask_tiers_rm.map((askRm) => {
      const rowB = {
        donor_segment: seg,
        prev_donations: prevDon,
        session_views: sessViews,
        is_mobile: isMobile,
        is_payday_week: isPayday,
        pet_urgency_prob: pLongStay,
        pet_age_log1p: feats.age_log1p,
        pet_is_dog: feats.is_dog,
        pet_photo_amt: feats.photo_amt,
        pet_health_issue: feats.health_issue,
        pet_needs_medical: needsMed,
        photo_quality_score: photoQuality,
        ask_rm: askRm,
        ask_log: Math.log(askRm),
        urgency_x_ask_log: pLongStay * Math.log(askRm / 25.0),
        seg_x_ask_log: seg * Math.log(askRm / 25.0),
      };
      const pConv = evalCompactLgbmSaabas(weights.models.model_b_donation_conversion, rowB).pred;
      return {
        ask_rm: askRm,
        ask_usd: Number((askRm * (weights.rm_to_usd || 0.225)).toFixed(2)),
        p_donate: pConv,
        expected_rm: askRm * pConv,
      };
    });

    const optimalTier = tiers.reduce((best, cur) => (cur.expected_rm > best.expected_rm ? cur : best), tiers[0]);
    const matchedMilestone = deriveCareMilestone(pet, optimalTier.ask_rm, weights);
    const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();

    return {
      latencyMs: Math.max(0.05, Number((t1 - t0).toFixed(2))),
      features: feats,
      pLongStay,
      pUnadopted,
      speedCont,
      speedClass,
      expectedDays,
      urgencyTier,
      basePriorProb: lsEval.baseProb,
      waterfallRaw: rawList,
      waterfallGrouped: groupedList,
      counterfactual: {
        actions: cfActions,
        cfLongStay: cfLs.pred,
        deltaLongStayPP: (cfLs.pred - pLongStay) * 100.0,
        cfDays,
        deltaDays: cfDays - expectedDays,
        suggestedPet: cfPet,
      },
      donation: {
        tiers,
        optimalTier,
        matchedMilestone,
      },
    };
  }

  // =========================================================================
  // 2. BILINGUAL ENGLISH + BAHASA MELAYU LISTING COACH (ZERO LLM API)
  // =========================================================================

  const BM_MARKERS = [
    "anjing", "kucing", "manja", "sihat", "vaksin", "divaksin", "cacing", "mandul",
    "dimandulkan", "kembiri", "rumah", "penyayang", "kanak-kanak", "haiwan", "sangat",
    "sudah", "belum", "mencari", "keluarga", "hubungi", "ambil", "suai", "kenal",
    "betina", "jantan", "kampung", "aktif", "tenang", "tandas", "dilatih", "dengan",
    "untuk", "yang", "dan", "tidak", "suka", "bulu", "comel", "setia", "mesra", "di"
  ];

  const EN_MARKERS = [
    "dog", "puppy", "cat", "kitten", "friendly", "gentle", "sweet", "playful",
    "vaccinated", "dewormed", "spayed", "neutered", "sterilized", "healthy",
    "loving", "home", "family", "kids", "children", "litter", "trained", "adopt",
    "adoption", "contact", "message", "meet", "shelter", "foster", "calm", "loves",
    "looking", "with", "and", "the", "for", "she", "he", "is"
  ];

  function analyzeBilingualBio(text, petContext) {
    const raw = String(text || "").trim();
    const lower = raw.toLowerCase();
    const words = raw ? raw.split(/\s+/).filter(Boolean) : [];
    const wordCount = words.length;
    const charCount = raw.length;

    const cleanTokens = lower.replace(/[^a-z0-9\-\s]/g, " ").split(/\s+/).filter(Boolean);
    let bmHits = 0;
    let enHits = 0;
    for (const tok of cleanTokens) {
      if (BM_MARKERS.includes(tok)) bmHits++;
      if (EN_MARKERS.includes(tok)) enHits++;
    }

    let language = "Empty";
    if (wordCount > 0) {
      if (bmHits >= 3 && enHits >= 3) language = "Bilingual EN + BM";
      else if (bmHits > enHits && bmHits >= 2) language = "Bahasa Melayu";
      else if (enHits >= 1) language = "English";
      else language = bmHits > 0 ? "Bahasa Melayu" : "English";
    }

    const warmRegex =
      /\b(sweet|gentle|loving|friendly|playful|cuddly|affectionate|loyal|cheerful|calm|adorable|happy|meet|hello|manja|comel|setia|mesra|penyayang|tenang|aktif|suka|sayang|baik|jinak)\b/g;
    const warmMatches = (lower.match(warmRegex) || []).length;
    const upperLetters = (raw.match(/[A-Z]/g) || []).length;
    const allLetters = (raw.match(/[A-Za-z]/g) || []).length;
    const shoutingPenalty = allLetters > 18 && upperLetters / allLetters > 0.55 ? 24 : 0;
    const punctSpamPenalty = (raw.match(/[!?]{3,}/g) || []).length * 10;
    const warmth = clamp(
      Math.round((wordCount > 0 ? 22 : 0) + Math.min(78, warmMatches * 17) - shoutingPenalty - punctSpamPenalty),
      0,
      100
    );

    let lengthScore = 0;
    if (wordCount >= 40 && wordCount <= 160) lengthScore = 78;
    else if (wordCount >= 22 && wordCount < 40) lengthScore = 52 + ((wordCount - 22) / 18) * 24;
    else if (wordCount > 160) lengthScore = Math.max(48, 78 - (wordCount - 160) * 0.25);
    else lengthScore = (wordCount / 22) * 48;
    const sentences = raw.split(/[.!?]+/).filter((s) => s.trim().length > 2).length;
    const structureBonus = sentences >= 3 ? 22 : sentences === 2 ? 14 : sentences === 1 ? 6 : 0;
    const clarity = clamp(Math.round(lengthScore + structureBonus - shoutingPenalty * 0.5), 0, 100);

    const hasVacc = /\b(vaccin\w*|vaksin\w*|divaksin\w*)\b/i.test(lower);
    const hasDeworm = /\b(deworm\w*|cacing|ubat cacing|flea|kutu)\b/i.test(lower);
    const hasSteril = /\b(spay\w*|neuter\w*|steril\w*|mandul\w*|dimandul\w*|kembiri)\b/i.test(lower);
    const hasHealth = /\b(healthy|vet|medical|sihat|doktor|rawatan|checkup)\b/i.test(lower);
    const medical = clamp(
      (hasVacc ? 32 : 0) + (hasDeworm ? 24 : 0) + (hasSteril ? 28 : 0) + (hasHealth ? 16 : 0),
      0,
      100
    );

    const hasKids = /\b(kid|kids|child|children|family|families|kanak|keluarga)\b/i.test(lower);
    const hasOtherPets = /\b(other pets|other cats|other dogs|cats|dogs|haiwan(?:\s+peliharaan)?\s+lain|kucing lain|anjing lain)\b/i.test(lower);
    const hasTrained = /\b(litter|house[- ]?train|potty|crate|leash|tandas|latih|dilatih|terlatih|pasir)\b/i.test(lower);
    const hasLifestyle = /\b(indoor|apartment|walk|nap|sofa|play|toys|dalam rumah|berjalan|bermain|aktif|tenang|manja|penyayang)\b/i.test(lower);
    const homeFit = clamp(
      (hasKids ? 28 : 0) + (hasOtherPets ? 22 : 0) + (hasTrained ? 28 : 0) + (hasLifestyle ? 22 : 0),
      0,
      100
    );

    const hasCta = /\b(contact|message|whatsapp|call|inquire|meet|visit|screen|adopt|hubungi|mesej|suai kenal|ambil|temujanji)\b/i.test(lower);
    const hasLoc =
      /\b(selangor|kuala lumpur|\bkl\b|penang|pulau pinang|johor|perak|ipoh|sabah|sarawak|melaka|kedah|pahang|kelantan|terengganu|negeri sembilan|subang|petaling|pj|shah alam|klang|jb|kk|kuching)\b/i.test(
        lower
      );
    const ctaLocation = clamp((hasCta ? 55 : 0) + (hasLoc ? 45 : 0), 0, 100);

    const totalScore = Math.round(
      0.22 * warmth + 0.22 * clarity + 0.24 * medical + 0.18 * homeFit + 0.14 * ctaLocation
    );

    const checklist = [];
    if (wordCount < 35) {
      checklist.push({
        status: "warn",
        en: `Bio is short (${wordCount} words). Aim for 45–120 words to build adopter trust.`,
        bm: `Bio agak pendek (${wordCount} perkataan). Sasarkan 45–120 perkataan untuk bina keyakinan.`,
      });
    } else {
      checklist.push({
        status: "pass",
        en: `Great bio length (${wordCount} words) with clear readability.`,
        bm: `Panjang bio sangat baik (${wordCount} perkataan) dan mudah dibaca.`,
      });
    }

    if (hasVacc && hasSteril) {
      checklist.push({
        status: "pass",
        en: "Vaccination & spay/neuter details clearly stated.",
        bm: "Status vaksinasi dan pemandulan dinyatakan dengan jelas.",
      });
    } else {
      checklist.push({
        status: "warn",
        en: `Mention medical status explicitly (${!hasVacc ? "vaccination" : ""}${!hasVacc && !hasSteril ? " & " : ""}${!hasSteril ? "spay/neuter plan" : ""}).`,
        bm: `Nyatakan status perubatan dengan jelas (${!hasVacc ? "vaksinasi" : ""}${!hasVacc && !hasSteril ? " & " : ""}${!hasSteril ? "pemandulan" : ""}).`,
      });
    }

    if (!hasTrained && !hasKids) {
      checklist.push({
        status: "warn",
        en: "Add home-fit notes (litter/house training, comfort with kids or other pets).",
        bm: "Tambah info kesesuaian rumah (latihan tandas/pasir, mesra kanak-kanak atau haiwan lain).",
      });
    } else {
      checklist.push({
        status: "pass",
        en: "Helpful home-fit & daily temperament cues included.",
        bm: "Maklumat kesesuaian rumah dan perangai harian disertakan.",
      });
    }

    if (!hasCta || !hasLoc) {
      checklist.push({
        status: "warn",
        en: "Include Malaysian city/state and a warm meet-and-greet call-to-action.",
        bm: "Sertakan lokasi negeri/bandar dan ajakan sesi suai kenal (WhatsApp/mesej).",
      });
    } else {
      checklist.push({
        status: "pass",
        en: "Clear Malaysian location and adoption call-to-action present.",
        bm: "Lokasi Malaysia dan seruan tindakan suai kenal dinyatakan dengan jelas.",
      });
    }

    if (shoutingPenalty > 0 || punctSpamPenalty > 0) {
      checklist.push({
        status: "warn",
        en: "Soften ALL-CAPS or repeated exclamation marks ('!!') for a calmer, trustworthy tone.",
        bm: "Kurangkan HURUF BESAR atau tanda seru berlebihan ('!!') agar nada lebih mesra.",
      });
    }

    if (petContext && !String(petContext.Name || "").trim()) {
      checklist.push({
        status: "warn",
        en: "Profile has no pet name yet — named PetFinder listings adopt significantly faster.",
        bm: "Profil belum ada nama haiwan — haiwan bernama lebih cepat mendapat keluarga baharu.",
      });
    }

    return {
      totalScore,
      language,
      wordCount,
      charCount,
      scores: { warmth, clarity, medical, homeFit, ctaLocation },
      checklist,
    };
  }

  function generateListingTemplate(pet, mode, traits, stateName, breedName) {
    const isDog = Number(pet.Type ?? 1) === 1;
    const name = String(pet.Name || "").trim() || (isDog ? "Sayang" : "Oyen");
    const age = Number(pet.Age ?? 12);
    const ageEn =
      age < 12 ? `${age}-month-old` : age % 12 === 0 ? `${Math.round(age / 12)}-year-old` : `${age}-month-old`;
    const ageBm = age < 12 ? `${age} bulan` : `${(age / 12).toFixed(age % 12 === 0 ? 0 : 1)} tahun`;
    const spEn = isDog ? "dog" : "cat";
    const spBm = isDog ? "anjing" : "kucing";
    const loc = stateName || "Selangor";
    const breedClean = breedName || (isDog ? "Mixed Breed" : "Domestic Short Hair");

    const vaccEn = Number(pet.Vaccinated) === 1 ? "vaccinated" : "scheduled for core vaccination";
    const dewormEn = Number(pet.Dewormed) === 1 ? "dewormed" : "receiving deworming care";
    const sterilEn =
      Number(pet.Sterilized) === 1
        ? "spayed/neutered"
        : age <= 4
        ? "too young for sterilization yet (shelter voucher available)"
        : "ready for sponsored spay/neuter";

    const vaccBm = Number(pet.Vaccinated) === 1 ? "sudah divaksin" : "dijadualkan untuk vaksinasi";
    const dewormBm = Number(pet.Dewormed) === 1 ? "diberi ubat cacing" : "sedang diberi rawatan cacing";
    const sterilBm =
      Number(pet.Sterilized) === 1
        ? "telah dimandulkan"
        : age <= 4
        ? "masih kecil untuk dimandulkan (baucar pemandulan disediakan)"
        : "sedia untuk tajaan pemandulan";

    const t = new Set(traits || ["affectionate", "trained"]);
    const traitBitsEn = [];
    const traitBitsBm = [];
    if (t.has("affectionate")) {
      traitBitsEn.push("deeply affectionate and loves gentle cuddles");
      traitBitsBm.push("sangat manja dan suka dibelai");
    }
    if (t.has("trained")) {
      traitBitsEn.push(isDog ? "house-trained and walks politely on leash" : "reliably litter-box trained for indoor life");
      traitBitsBm.push(isDog ? "terlatih di dalam rumah dan patuh berjalan" : "pandai menggunakan tandas pasir untuk kehidupan dalam rumah");
    }
    if (t.has("kids")) {
      traitBitsEn.push("patient and friendly with children");
      traitBitsBm.push("mesra dan penyabar dengan kanak-kanak");
    }
    if (t.has("pets")) {
      traitBitsEn.push("gets along peacefully with other gentle pets");
      traitBitsBm.push("mudah bergaul dengan haiwan peliharaan lain");
    }
    if (t.has("calm")) {
      traitBitsEn.push("calm, low-drama companion ideal for cozy homes");
      traitBitsBm.push("tenang dan sesuai sebagai teman setia di rumah");
    }
    if (traitBitsEn.length === 0) {
      traitBitsEn.push("sweet, resilient, and eager to bond with a kind family");
      traitBitsBm.push("baik hati, penyayang, dan sedia membina ikatan dengan keluarga baharu");
    }

    const enBio =
      `Meet ${name}, a lovely ${ageEn} ${breedClean} ${spEn} currently cared for in ${loc}. ` +
      `${name} is ${traitBitsEn.join(", ")}. ` +
      `Health & care update: ${name} is healthy, ${vaccEn}, ${dewormEn}, and ${sterilEn}. ` +
      `We are looking for a responsible, loving indoor home where ${name} can finally feel safe. ` +
      `Message or WhatsApp our shelter team in ${loc} today to arrange a friendly meet-and-greet!`;

    const bmBio =
      `Kenali ${name}, seekor ${spBm} (${breedClean}) berusia ${ageBm} yang kini dijaga di ${loc}. ` +
      `${name} ${traitBitsBm.join(" serta ")}. ` +
      `Status kesihatan: ${name} sihat, ${vaccBm}, ${dewormBm}, dan ${sterilBm}. ` +
      `Kami sedang mencari keluarga penyayang di ${loc} yang sanggup menjaga ${name} sebagai ahli keluarga selamanya. ` +
      `Hubungi atau WhatsApp pasukan penyelamat kami untuk sesi suai kenal!`;

    if (mode === "bm") return bmBio;
    if (mode === "bilingual") return `${enBio}\n\n[Bahasa Melayu]\n${bmBio}`;
    return enBio;
  }

  // =========================================================================
  // 3. CLIENT-SIDE PHOTO PIXEL ANALYZER (PURE HTML5 CANVAS, $0 COMPUTE)
  // =========================================================================

  function hammingHex64(hexA, hexB) {
    if (!hexA || !hexB || hexA.length !== hexB.length) return 64;
    let dist = 0;
    for (let i = 0; i < hexA.length; i++) {
      let x = parseInt(hexA[i], 16) ^ parseInt(hexB[i], 16);
      while (x > 0) {
        dist += x & 1;
        x >>= 1;
      }
    }
    return dist;
  }

  function computeDHashFromGray(gray, w, h) {
    const gw = 9;
    const gh = 8;
    const grid = new Float64Array(gw * gh);
    for (let gy = 0; gy < gh; gy++) {
      const y0 = Math.floor((gy * h) / gh);
      const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * h) / gh));
      for (let gx = 0; gx < gw; gx++) {
        const x0 = Math.floor((gx * w) / gw);
        const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * w) / gw));
        let sum = 0;
        let cnt = 0;
        for (let y = y0; y < y1; y++) {
          const rowOff = y * w;
          for (let x = x0; x < x1; x++) {
            sum += gray[rowOff + x];
            cnt++;
          }
        }
        grid[gy * gw + gx] = sum / Math.max(cnt, 1);
      }
    }
    let hex = "";
    for (let gy = 0; gy < gh; gy++) {
      let byteVal = 0;
      for (let gx = 0; gx < 8; gx++) {
        byteVal = (byteVal << 1) | (grid[gy * gw + gx] > grid[gy * gw + gx + 1] ? 1 : 0);
      }
      hex += byteVal.toString(16).padStart(2, "0");
    }
    return hex;
  }

  function analyzeImagePixels(rgba, width, height, origWidth, origHeight, pawFlags, weights) {
    const W = width;
    const H = height;
    const origW = origWidth || W;
    const origH = origHeight || H;
    const nPix = W * H;

    const gray = new Float32Array(nPix);
    const sat = new Float32Array(nPix);
    const hist = new Uint32Array(256);

    let lumaSum = 0;
    let darkClip = 0;
    let brightClip = 0;
    let rSum = 0;
    let bSum = 0;

    for (let i = 0; i < nPix; i++) {
      const p = i * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      gray[i] = y;
      lumaSum += y;
      rSum += r;
      bSum += b;
      const yi = Math.max(0, Math.min(255, Math.round(y)));
      hist[yi]++;
      if (y < 20) darkClip++;
      if (y > 240) brightClip++;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      sat[i] = mx > 0 ? (mx - mn) / mx : 0;
    }

    const meanLuma = lumaSum / Math.max(nPix, 1);
    let varLuma = 0;
    for (let i = 0; i < nPix; i++) {
      const d = gray[i] - meanLuma;
      varLuma += d * d;
    }
    const stdLuma = Math.sqrt(varLuma / Math.max(nPix, 1));

    let cum = 0;
    let p5 = 0;
    let p95 = 255;
    const t5 = nPix * 0.05;
    const t95 = nPix * 0.95;
    for (let v = 0; v < 256; v++) {
      cum += hist[v];
      if (cum >= t5 && p5 === 0) p5 = v;
      if (cum >= t95) {
        p95 = v;
        break;
      }
    }

    let lapSum = 0;
    let lapSqSum = 0;
    let lapCnt = 0;
    let centerEdgeSum = 0;
    let centerSatSum = 0;
    let centerCnt = 0;
    let borderEdgeSum = 0;
    let borderSatSum = 0;
    let borderCnt = 0;

    const cx0 = Math.floor(W * 0.22);
    const cx1 = Math.floor(W * 0.78);
    const cy0 = Math.floor(H * 0.18);
    const cy1 = Math.floor(H * 0.82);

    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const idx = row + x;
        const c = gray[idx];
        const lap = 4 * c - gray[idx - 1] - gray[idx + 1] - gray[idx - W] - gray[idx + W];
        lapSum += lap;
        lapSqSum += lap * lap;
        lapCnt++;

        const gx = gray[idx + 1] - gray[idx - 1];
        const gy = gray[idx + W] - gray[idx - W];
        const grad = Math.sqrt(gx * gx + gy * gy);

        if (x >= cx0 && x <= cx1 && y >= cy0 && y <= cy1) {
          centerEdgeSum += grad;
          centerSatSum += sat[idx];
          centerCnt++;
        } else {
          borderEdgeSum += grad;
          borderSatSum += sat[idx];
          borderCnt++;
        }
      }
    }

    const lapMean = lapSum / Math.max(lapCnt, 1);
    const lapVariance = Math.max(0, lapSqSum / Math.max(lapCnt, 1) - lapMean * lapMean);
    const centerEdge = centerEdgeSum / Math.max(centerCnt, 1);
    const borderEdge = borderEdgeSum / Math.max(borderCnt, 1);
    const centerSat = centerSatSum / Math.max(centerCnt, 1);
    const borderSat = borderSatSum / Math.max(borderCnt, 1);

    const framingRatio = (centerEdge + 1.5) / (borderEdge + 1.5);
    const satRatio = (centerSat + 0.08) / (borderSat + 0.08);
    const warmthCast = (rSum - bSum) / Math.max(nPix * 255, 1);

    const aspectRatio = origW / Math.max(origH, 1);
    const minDim = Math.min(origW, origH);
    const brightness01 = clamp(meanLuma / 255.0, 0, 1);
    const contrast01 = clamp(stdLuma / 72.0, 0, 1);
    const sharpness01 = clamp((Math.log1p(lapVariance) - 2.6) / 4.6, 0, 1);
    const framing01 = clamp((framingRatio - 0.65) / 1.15 + (satRatio - 0.9) * 0.2, 0, 1);

    const resScore = minDim >= 600 ? 100 : minDim >= 420 ? 84 : minDim >= 300 ? 64 : 38;
    const aspectScore = aspectRatio >= 0.72 && aspectRatio <= 1.65 ? 100 : aspectRatio >= 0.55 && aspectRatio <= 2.1 ? 74 : 42;
    const brightScore = clamp(Math.round(100 - Math.abs(brightness01 - 0.54) * 210 - (darkClip / nPix) * 45 - (brightClip / nPix) * 45), 10, 100);
    const contrastScore = clamp(Math.round(contrast01 * 88 + ((p95 - p5) / 255) * 18), 10, 100);
    const sharpScore = clamp(Math.round(sharpness01 * 100), 5, 100);
    const frameScore = clamp(Math.round(framing01 * 100), 15, 100);

    const readinessScore = Math.round(
      0.16 * resScore +
      0.10 * aspectScore +
      0.20 * brightScore +
      0.16 * contrastScore +
      0.24 * sharpScore +
      0.14 * frameScore
    );

    const grade = readinessScore >= 80 ? "A" : readinessScore >= 66 ? "B" : readinessScore >= 52 ? "C" : "D";

    let pawScore = 38.0;
    if (weights && weights.models && weights.models.model_c_pawpularity_metadata) {
      const cModel = weights.models.model_c_pawpularity_metadata;
      const flagsRow = {};
      for (const col of cModel.feature_names) {
        flagsRow[col] = pawFlags && pawFlags[col] ? 1.0 : 0.0;
      }
      if (sharpScore < 42) flagsRow["Blur"] = 1.0;
      const basePaw = evalCompactLgbmSaabas(cModel, flagsRow).pred;
      const canvasAdj =
        14.0 * (sharpness01 - 0.5) +
        9.0 * (contrast01 - 0.5) +
        7.0 * (framing01 - 0.5) -
        14.0 * Math.abs(brightness01 - 0.54);
      pawScore = Number(clamp(basePaw + canvasAdj, 8, 96).toFixed(1));
    }

    const tips = [];
    if (resScore < 75) {
      tips.push({
        status: "warn",
        en: `Compact resolution (${origW}x${origH}px). Aim for 600px+ on the shortest side so adopters see eye & coat clarity.`,
        bm: `Resolusi sederhana (${origW}x${origH}px). Ambil gambar sekurang-kurangnya 600px agar wajah haiwan lebih jelas.`,
      });
    } else {
      tips.push({
        status: "pass",
        en: `Crisp listing resolution (${origW}x${origH}px, aspect ${aspectRatio.toFixed(2)}:1).`,
        bm: `Resolusi foto baik (${origW}x${origH}px, nisbah ${aspectRatio.toFixed(2)}:1).`,
      });
    }

    if (brightness01 < 0.36) {
      tips.push({
        status: "warn",
        en: `Underexposed / dim lighting (Luma ${Math.round(brightness01 * 100)}%). Shoot near a sunlit doorway or shaded porch.`,
        bm: `Foto agak gelap (Luma ${Math.round(brightness01 * 100)}%). Bawa haiwan dekat pintu bercahaya atau beranda teduh.`,
      });
    } else if (brightness01 > 0.78) {
      tips.push({
        status: "warn",
        en: "Highlights look overexposed. Avoid harsh direct noon sun or camera flash.",
        bm: "Foto terlalu terang. Elakkan cahaya matahari terik terus atau lampu kilat kamera.",
      });
    } else {
      tips.push({
        status: "pass",
        en: `Balanced exposure (Luma ${Math.round(brightness01 * 100)}%) & dynamic range (${p95 - p5}/255).`,
        bm: `Pencahayaan seimbang (Luma ${Math.round(brightness01 * 100)}%) dan julat dinamik baik.`,
      });
    }

    if (sharpScore < 50) {
      tips.push({
        status: "warn",
        en: `Soft focus or motion blur (Laplacian sharpness ${sharpScore}/100). Stabilize phone and tap to focus on eyes.`,
        bm: `Foto agak kabur (Ketajaman Laplacian ${sharpScore}/100). Pegang telefon stabil dan fokus pada mata.`,
      });
    } else {
      tips.push({
        status: "pass",
        en: `Strong edge sharpness & eye focus proxy (${sharpScore}/100).`,
        bm: `Ketajaman imej dan fokus mata memuaskan (${sharpScore}/100).`,
      });
    }

    if (frameScore < 50) {
      tips.push({
        status: "warn",
        en: "Background edges compete with the subject (cage bars or busy tiles). Step closer and center the face.",
        bm: "Latar belakang agak berserabut (sangkar atau jubin). Dekatkan kamera dan pusatkan wajah haiwan.",
      });
    } else {
      tips.push({
        status: "pass",
        en: `Clean center subject framing (Center/Border ratio ${framingRatio.toFixed(2)}x).`,
        bm: `Bingkai subjek di tengah sangat menarik (nisbah tengah/tepi ${framingRatio.toFixed(2)}x).`,
      });
    }

    const dHash = computeDHashFromGray(gray, W, H);

    return {
      readinessScore,
      grade,
      pawScore,
      dHash,
      metrics: {
        width: origW,
        height: origH,
        aspectRatio: Number(aspectRatio.toFixed(2)),
        brightnessPct: Math.round(brightness01 * 100),
        contrastScore,
        sharpScore,
        frameScore,
        lapVariance: Number(lapVariance.toFixed(1)),
        framingRatio: Number(framingRatio.toFixed(2)),
        warmthCast: Number(warmthCast.toFixed(3)),
      },
      tips,
    };
  }

  // =========================================================================
  // 4. $0.00/MO DEPLOYMENT ECONOMICS & SHELTER MARGIN CALCULATOR
  // =========================================================================

  function computeDeploymentEconomics(visitors, photosPerVisitor, biosPerVisitor, convRatePct, avgDonationRm, rmToUsd) {
    const v = Math.max(100, Number(visitors || 25000));
    const p = Math.max(1, Number(photosPerVisitor || 2));
    const b = Math.max(1, Number(biosPerVisitor || 2));
    const conv = clamp(Number(convRatePct || 7.5), 0.5, 40) / 100.0;
    const avgRm = Math.max(10, Number(avgDonationRm || 42));
    const fx = Number(rmToUsd || 0.225);

    const grossRm = v * conv * avgRm;
    const grossUsd = grossRm * fx;
    const gwFeePct = 0.02 + 0.5 / avgRm;
    const gwFeeRm = grossRm * gwFeePct;

    const pawNetRm = grossRm - gwFeeRm;
    const pawMarginPct = (pawNetRm / Math.max(grossRm, 1)) * 100.0;

    const llmInfraUsd = 25.0 + v * (p * 0.0035 + b * 0.002);
    const llmInfraRm = llmInfraUsd / fx;
    const llmNetRm = grossRm - gwFeeRm - llmInfraRm;
    const llmMarginPct = (llmNetRm / Math.max(grossRm, 1)) * 100.0;

    const gpuNodes = Math.max(1, Math.ceil(v / 60000));
    const gpuInfraUsd = 45.0 + gpuNodes * 340.0;
    const gpuInfraRm = gpuInfraUsd / fx;
    const gpuNetRm = grossRm - gwFeeRm - gpuInfraRm;
    const gpuMarginPct = (gpuNetRm / Math.max(grossRm, 1)) * 100.0;

    const annualSavedVsLlmUsd = llmInfraUsd * 12;
    const annualSavedVsGpuUsd = gpuInfraUsd * 12;
    const annualSavedRm = annualSavedVsLlmUsd / fx;
    const mealsFunded = Math.floor(annualSavedRm / 15);
    const vaccinesFunded = Math.floor(annualSavedRm / 60);

    return {
      visitors: v,
      grossRm: Number(grossRm.toFixed(2)),
      grossUsd: Number(grossUsd.toFixed(2)),
      stacks: [
        {
          id: "pawfund",
          name: "PawFund Static Browser ML (GitHub / Cloudflare Pages)",
          monthlyInfraUsd: 0.0,
          costPer1kUsd: 0.0,
          netMarginPct: Number(pawMarginPct.toFixed(1)),
          cssClass: "zero",
        },
        {
          id: "llm_api",
          name: "Cloud Vision + LLM API Stack",
          monthlyInfraUsd: Number(llmInfraUsd.toFixed(2)),
          costPer1kUsd: Number(((llmInfraUsd / v) * 1000).toFixed(2)),
          netMarginPct: Number(llmMarginPct.toFixed(1)),
          cssClass: "llm",
        },
        {
          id: "cloud_gpu",
          name: "Dedicated Cloud GPU Server (T4 / L4)",
          monthlyInfraUsd: Number(gpuInfraUsd.toFixed(2)),
          costPer1kUsd: Number(((gpuInfraUsd / v) * 1000).toFixed(2)),
          netMarginPct: Number(gpuMarginPct.toFixed(1)),
          cssClass: "gpu",
        },
      ],
      annualSavedVsLlmUsd: Number(annualSavedVsLlmUsd.toFixed(0)),
      annualSavedVsGpuUsd: Number(annualSavedVsGpuUsd.toFixed(0)),
      annualSavedRm: Number(annualSavedRm.toFixed(0)),
      mealsFunded,
      vaccinesFunded,
    };
  }

  // =========================================================================
  // 5. CSV HELPERS (RFC-4180 SAFE EXPORT & SIMPLE BROWSER IMPORT)
  // =========================================================================

  function escapeCsvCell(val) {
    const s = String(val ?? "");
    if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
    return s;
  }

  function buildQueueCsv(queueItems, weights, stateMap) {
    const headers = [
      "PetID", "Name", "Species", "State", "AgeMonths", "PhotoAmt", "FeeRM",
      "UrgencyTier", "LongStayRiskPct", "Unadopted100dPct", "PredictedSpeedClass",
      "EstimatedWaitDays", "BioScore", "OptimalAskRM", "TopRiskDriver", "RecommendedAction"
    ];
    const rows = [headers.join(",")];
    for (const pet of queueItems) {
      const res = scorePetProfile(pet, weights, { donor_segment: 1 }, null);
      const bio = analyzeBilingualBio(pet.Description, pet);
      const topDriver = res.waterfallGrouped[0]
        ? `${res.waterfallGrouped[0].en} (${res.waterfallGrouped[0].pp >= 0 ? "+" : ""}${res.waterfallGrouped[0].pp.toFixed(1)}pp)`
        : "Balanced";
      const action = res.counterfactual.actions[0] || "Ready for featured promotion";
      const line = [
        pet.id || "",
        pet.Name || pet.display_fallback || "(Unnamed)",
        Number(pet.Type) === 1 ? "Dog" : "Cat",
        stateMap[String(pet.State)] || String(pet.State),
        pet.Age,
        pet.PhotoAmt,
        pet.Fee,
        res.urgencyTier,
        (res.pLongStay * 100).toFixed(1),
        (res.pUnadopted * 100).toFixed(1),
        res.speedClass,
        res.expectedDays,
        bio.totalScore,
        res.donation.matchedMilestone.rm,
        topDriver,
        action,
      ].map(escapeCsvCell);
      rows.push(line.join(","));
    }
    return rows.join("\n");
  }

  function parseSimpleCsv(csvText) {
    const lines = String(csvText || "")
      .replace(/\r\n/g, "\n")
      .replace(/\r/g, "\n")
      .split("\n")
      .filter((l) => l.trim().length > 0);
    if (lines.length < 2) return [];

    function splitLine(line) {
      const cells = [];
      let cur = "";
      let inQ = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (inQ) {
          if (ch === '"' && line[i + 1] === '"') {
            cur += '"';
            i++;
          } else if (ch === '"') {
            inQ = false;
          } else {
            cur += ch;
          }
        } else if (ch === '"') {
          inQ = true;
        } else if (ch === ",") {
          cells.push(cur.trim());
          cur = "";
        } else {
          cur += ch;
        }
      }
      cells.push(cur.trim());
      return cells;
    }

    const headers = splitLine(lines[0]);
    const out = [];
    for (let r = 1; r < Math.min(lines.length, 201); r++) {
      const cols = splitLine(lines[r]);
      const obj = {};
      headers.forEach((h, idx) => {
        obj[h] = cols[idx] !== undefined ? cols[idx] : "";
      });
      const isCat = Number(obj.Type) === 2 || String(obj.Species || "").toLowerCase().includes("cat");
      out.push({
        id: obj.PetID || obj.id || `CSV-${String(r).padStart(3, "0")}`,
        photo: isCat ? "assets/pets/cf7d3eec0-1.jpg" : "assets/pets/ea159d8da-1.jpg",
        Name: obj.Name || "",
        Type: isCat ? 2 : 1,
        Age: Number(obj.Age || obj.AgeMonths || 12),
        Breed1: Number(obj.Breed1 || (isCat ? 266 : 307)),
        Breed2: Number(obj.Breed2 || 0),
        Gender: Number(obj.Gender || 1),
        Color1: Number(obj.Color1 || 1),
        Color2: Number(obj.Color2 || 0),
        Color3: Number(obj.Color3 || 0),
        MaturitySize: Number(obj.MaturitySize || 2),
        FurLength: Number(obj.FurLength || 1),
        Vaccinated: Number(obj.Vaccinated || 2),
        Dewormed: Number(obj.Dewormed || 2),
        Sterilized: Number(obj.Sterilized || 2),
        Health: Number(obj.Health || 1),
        Quantity: Number(obj.Quantity || 1),
        Fee: Number(obj.Fee || obj.FeeRM || 0),
        State: Number(obj.State || 41326),
        PhotoAmt: Number(obj.PhotoAmt || 1),
        VideoAmt: Number(obj.VideoAmt || 0),
        Description: obj.Description || "",
      });
    }
    return out;
  }

  // =========================================================================
  // 6. BILINGUAL UI TRANSLATIONS (EN / BM — ZERO EMOJIS)
  // =========================================================================

  const I18N = {
    en: {
      tabTriage: "Adopt & Triage",
      tabCoach: "Listing Coach",
      tabPhoto: "Photo Lab",
      tabQueue: "Queue & $0 Economics",
      modeDonor: "Donor",
      modeRescuer: "Rescuer",
      heroTitle: "Find Malaysian shelter pets waiting longest. Sponsor real care in two clicks.",
      heroDesc: "14,993 PetFinder.my profiles · 5-fold RescuerID CV · 0% shelter leakage · 100% browser LightGBM + SHAP at $0.00/mo server cost.",
      chipCost: "Hosting & ML",
      chipCalib: "Platt OOF ECE",
      chipLatency: "Browser Inference",
      galleryTitle: "Malaysian Shelter Gallery",
      fltAll: "All Pets (12)",
      fltDogs: "Dogs (6)",
      fltCats: "Cats (6)",
      fltUrgent: "Urgent (>70%)",
      btnShowAll: "Show all 12",
      linkEditRescuer: "Rescuer Studio (18 fields) ->",
      linkOpenCoach: "Polish EN/BM bio",
      linkOpenPhoto: "Audit photo",
      btnAddQueue: "+ Save to Queue",
      btnBackDonor: "Donor View",
      sponsorTitle: "Sponsor Shelter Care (Model B Ask Optimizer)",
      sponsorSub: "Matches pet urgency and donor profile to the highest-impact Malaysian Ringgit (RM) milestone.",
      lblDonorSeg: "Donor Profile",
      lblPayday: "Malaysian Payday Window (25th–2nd)",
      btnSponsorNow: "Sponsor Now (Sandbox)",
      sandboxNotice: "Sandbox checkout notice: Zero real card or payment is charged. Simulated pledges are logged locally in your browser to demonstrate the fundraising loop.",
      formTitle: "Rescuer Intake Profile (Live 36-Tree LightGBM)",
      formSub: "Edit any attribute to re-run Platt-calibrated triage and Saabas SHAP live in <1 ms.",
      btnReset: "Reset",
      lblName: "Pet Name",
      lblSpecies: "Species",
      lblAge: "Age (Months)",
      lblGender: "Gender",
      lblBreed1: "Primary Breed",
      lblBreed2: "Secondary Breed",
      lblState: "Malaysian State",
      lblSize: "Maturity Size",
      lblFur: "Fur Length",
      lblColors: "Coat Colors",
      lblVacc: "Vaccinated",
      lblDeworm: "Dewormed",
      lblSteril: "Spayed / Neutered",
      lblHealth: "Health Condition",
      lblPhotos: "Uploaded Photos",
      lblFee: "Adoption Fee (RM)",
      lblQty: "Quantity",
      lblVideo: "Videos",
      lblDesc: "Listing Description (EN / BM — synced with Listing Coach)",
      triageResultTitle: "Calibrated Adoption-Speed Forecast",
      kpiRiskLabel: "Long-Stay Risk (>30d)",
      mini100d: "100+ Day Risk",
      miniDays: "Expected Wait",
      kpiReadyLabel: "Bio & Photo",
      wfTitle: "Exact Saabas SHAP Waterfall",
      wfSub: "Tree-path attributions summing exactly from base prior to calibrated risk.",
      btnApplyCf: "Apply Recommended Fixes",
      coachEditorTitle: "Bilingual EN + Bahasa Melayu Listing Coach",
      coachTextareaLbl: "Pet Listing Description (Live Synced with Triage Scorer)",
      coachTraitsLbl: "Include pet traits in one-click bilingual templates:",
      coachImpactTitle: "Live LightGBM Bio Impact",
      coachScoreTitle: "Listing Quality Scorecard",
      coachScoreSub: "Clear medical facts, temperament, and Malaysian location cut adopter hesitation.",
      photoLabTitle: "Real-Photo HTML5 Canvas Readiness Lab",
      photoLabSub: "100% browser-local pixel inspection on real PetFinder.my JPEGs — brightness, contrast, Laplacian sharpness, 64-bit dHash & Model C Pawpularity ($0 API cost).",
      demoPhotosLbl: "Compare real PetFinder.my shelter JPEGs:",
      lblOverlay: "Framing Guide",
      dropTitle: "Upload Local Photo",
      pawFlagsTitle: "PetFinder Pawpularity Composition Flags (Model C — 9,912 Real Photos):",
      cardGenTitle: "Shareable Bilingual Adoption Card (PNG)",
      cardGenSub: "Rendered purely in-browser on Canvas using the real PetFinder.my photo.",
      btnDownloadCard: "Download PNG Card",
      costTitle: "$0.00/mo Deployment Cost & Shelter Margin Calculator",
      costSub: "Static GitHub/Cloudflare Pages + 169 KB browser LightGBM vs Cloud LLM & GPU APIs.",
      auditTitle: "Model Card & OOF Reliability",
      auditSub: "5-Fold StratifiedGroupKFold(RescuerID) · 0 rescuer overlap.",
      commTitle: "Community Squad & Anti-Abuse Guard",
      queueTitle: "Shelter Batch Triage Queue",
      queueSub: "Prioritize photography, bilingual copywriting, and micro-sponsorship across your entire shelter roster.",
      btnImportCsv: "Import CSV",
      btnExportCsv: "Export Triage CSV",
    },
    bm: {
      tabTriage: "Ambil & Triaj",
      tabCoach: "Jurulatih Bio",
      tabPhoto: "Makmal Foto",
      tabQueue: "Baris Gilir & Kos $0",
      modeDonor: "Penderma",
      modeRescuer: "Penyelamat",
      heroTitle: "Temui haiwan perlindungan Malaysia paling lama menunggu. Taja penjagaan dalam dua klik.",
      heroDesc: "14,993 profil PetFinder.my · CV berkumpulan RescuerID 5-lipatan · 0% kebocoran · LightGBM + SHAP 100% pelayar pada kos pelayan $0.00/bln.",
      chipCost: "Hos & ML",
      chipCalib: "Kalibrasi ECE",
      chipLatency: "Masa Pelayar",
      galleryTitle: "Galeri Haiwan Perlindungan Malaysia",
      fltAll: "Semua Haiwan (12)",
      fltDogs: "Anjing (6)",
      fltCats: "Kucing (6)",
      fltUrgent: "Segera (>70%)",
      btnShowAll: "Papar semua 12",
      linkEditRescuer: "Sunting 18 ciri (Studio Penyelamat) ->",
      linkOpenCoach: "Kemaskan bio EN/BM",
      linkOpenPhoto: "Audit foto",
      btnAddQueue: "+ Simpan ke Baris Gilir",
      btnBackDonor: "Paparan Penderma",
      sponsorTitle: "Taja Penjagaan Perlindungan (Pengoptimum Model B)",
      sponsorSub: "Memadankan keperluan haiwan dengan mercu tanda penjagaan Ringgit Malaysia (RM) berimpak tinggi.",
      lblDonorSeg: "Profil Penderma",
      lblPayday: "Minggu Gaji Malaysia (25hb–2hb)",
      btnSponsorNow: "Taja Sekarang (Simulasi)",
      sandboxNotice: "Notis kotak pasir: Tiada caj kad atau bayaran sebenar. Ikrar simulasi direkodkan setempat dalam pelayar anda.",
      formTitle: "Profil Kemasukan Penyelamat (LightGBM 36-Pokok)",
      formSub: "Ubah mana-mana ciri untuk menjalankan triaj berkalibrasi Platt & SHAP dalam <1 ms.",
      btnReset: "Set Semula",
      lblName: "Nama Haiwan",
      lblSpecies: "Spesies",
      lblAge: "Umur (Bulan)",
      lblGender: "Jantina",
      lblBreed1: "Baka Utama",
      lblBreed2: "Baka Kedua",
      lblState: "Negeri Malaysia",
      lblSize: "Saiz Dewasa",
      lblFur: "Panjang Bulu",
      lblColors: "Bilangan Warna",
      lblVacc: "Vaksinasi",
      lblDeworm: "Ubat Cacing",
      lblSteril: "Sudah Dimandulkan",
      lblHealth: "Tahap Kesihatan",
      lblPhotos: "Bilangan Foto",
      lblFee: "Yuran Pengambilan (RM)",
      lblQty: "Bilangan",
      lblVideo: "Video",
      lblDesc: "Penerangan Profil (EN / BM — disegerakkan dengan Jurulatih Bio)",
      triageResultTitle: "Ramalan Kelajuan Pengambilan Berkalibrasi",
      kpiRiskLabel: "Risiko Tinggal Lama (>30h)",
      mini100d: "Risiko >100 Hari",
      miniDays: "Anggaran Tunggu",
      kpiReadyLabel: "Bio & Foto",
      wfTitle: "Air Terjun SHAP Saabas Tepat",
      wfSub: "Atribusi laluan pokok tepat dari asas ke risiko berkalibrasi.",
      btnApplyCf: "Guna Cadangan Pembaikan",
      coachEditorTitle: "Jurulatih Penyenaraian Dwibahasa EN + BM",
      coachTextareaLbl: "Penerangan Profil Haiwan (Disegerakkan Dengan Skor Triaj)",
      coachTraitsLbl: "Pilih sifat untuk dimasukkan dalam templat dwibahasa satu klik:",
      coachImpactTitle: "Impak Bio LightGBM Langsung",
      coachScoreTitle: "Kad Skor Kualiti Penyenaraian",
      coachScoreSub: "Info perubatan, perangai dan lokasi Malaysia mengurangkan keraguan pengambil.",
      photoLabTitle: "Makmal Kesediaan Foto Sebenar HTML5 Canvas",
      photoLabSub: "Pemeriksaan piksel 100% dalam pelayar pada JPEG sebenar PetFinder.my — kecerahan, kontras, ketajaman Laplacian, dHash 64-bit & Pawpularity Model C (kos API $0).",
      demoPhotosLbl: "Bandingkan foto sebenar PetFinder.my:",
      lblOverlay: "Panduan Bingkai",
      dropTitle: "Muat Naik Foto Tempatan",
      pawFlagsTitle: "Bendera Komposisi Pawpularity PetFinder (Model C — 9,912 Foto Sebenar):",
      cardGenTitle: "Kad Pengambilan Dwibahasa Untuk Kongsi (PNG)",
      cardGenSub: "Dijana sepenuhnya dalam pelayar pada Canvas menggunakan foto sebenar PetFinder.my.",
      btnDownloadCard: "Muat Turun Kad PNG",
      costTitle: "Kalkulator Kos Penempatan $0.00/bln & Margin Perlindungan",
      costSub: "GitHub/Cloudflare Pages statik + LightGBM pelayar 169 KB berbanding Cloud LLM & GPU.",
      auditTitle: "Kad Model & Kebolehpercayaan OOF",
      auditSub: "5-Fold StratifiedGroupKFold(RescuerID) · 0 pertindihan penyelamat.",
      commTitle: "Skuad Komuniti & Pengawal Anti-Salah Guna",
      queueTitle: "Baris Gilir Triaj Berkelompok Rumah Perlindungan",
      queueSub: "Utamakan fotografi, penulisan dwibahasa dan tajaan mikro merentas seluruh senarai haiwan.",
      btnImportCsv: "Import CSV",
      btnExportCsv: "Eksport CSV Triaj",
    },
  };

  // =========================================================================
  // 7. BROWSER APPLICATION CONTROLLER (REAL PHOTOS + DUAL PERSONA + CANVAS)
  // =========================================================================

  const PAW_FLAG_LIST = [
    { key: "Eyes", label: "Eyes Visible" },
    { key: "Face", label: "Clear Face" },
    { key: "Near", label: "Close Framing" },
    { key: "Blur", label: "Blurry Shot" },
    { key: "Occlusion", label: "Cage / Occlusion" },
    { key: "Accessory", label: "Collar / Toy" },
    { key: "Group", label: "Group Photo" },
  ];

  const REAL_PHOTO_PRESETS = {
    dim_real: {
      petId: "PF-MY-011",
      src: "assets/pets/c06d167ca-1.jpg",
      label: "c06d167ca-1.jpg · Kelabu (Dim Shelter Carrier)",
      flags: { Eyes: 1, Face: 1, Near: 1, Blur: 1, Occlusion: 1, Accessory: 0, Group: 0 },
    },
    mid_real: {
      petId: "PF-MY-009",
      src: "assets/pets/61fa73996-1.jpg",
      label: "61fa73996-1.jpg · Comot (Mid Indoor Tile Shot)",
      flags: { Eyes: 0, Face: 1, Near: 0, Blur: 0, Occlusion: 0, Accessory: 1, Group: 0 },
    },
    crisp_real: {
      petId: "PF-MY-012",
      src: "assets/pets/850a43f90-1.jpg",
      label: "850a43f90-1.jpg · Hunter (Crisp Daylight Portrait)",
      flags: { Eyes: 1, Face: 1, Near: 1, Blur: 0, Occlusion: 0, Accessory: 0, Group: 0 },
    },
  };

  async function initBrowserApp() {
    const state = {
      lang: "en",
      persona: "donor",
      galleryFilter: "all",
      galleryExpanded: false,
      weights: null,
      samples: [],
      queue: [],
      currentPet: null,
      activeSampleId: null,
      wfGrouped: true,
      selectedAskRm: null,
      donorSegment: 1,
      paydayWeek: 0,
      photoMetrics: null,
      photoPresetKey: "active",
      photoSourceLabel: "",
      photoImageBitmap: null,
      pawFlags: { Eyes: 1, Face: 1, Near: 1, Blur: 0, Occlusion: 0, Accessory: 0, Group: 0 },
      selectedTraits: new Set(["affectionate", "trained"]),
      community: loadCommunityState(),
      breedMap: {},
      stateMap: {},
      lastTriage: null,
      lastBio: null,
    };

    function loadCommunityState() {
      try {
        const raw = localStorage.getItem("pawfund_optc_community_v1");
        if (raw) return JSON.parse(raw);
      } catch (_) {}
      return {
        points: 40,
        sessionActions: 0,
        maxSessionActions: 10,
        seenHashes: [],
        blockedDuplicates: 0,
        ledger: [
          {
            ts: "Sandbox Demo",
            kind: "pledge",
            text: "RM 50 simulated pledge -> Johor Roadside Pair (Core Vaccine & Intake Check)",
          },
          {
            ts: "Community Squad",
            kind: "verify",
            text: "Verified Bilingual EN+BM bio clarity for Oyen (+15 pts)",
          },
        ],
      };
    }

    function saveCommunityState() {
      try {
        localStorage.setItem("pawfund_optc_community_v1", JSON.stringify(state.community));
      } catch (_) {}
    }

    function showToast(msg) {
      const el = document.getElementById("toast");
      if (!el) return;
      el.textContent = msg;
      el.classList.add("show");
      clearTimeout(el._timer);
      el._timer = setTimeout(() => el.classList.remove("show"), 2600);
    }

    // Load local static JSON files (0 external API calls!)
    try {
      const [wResp, sResp] = await Promise.all([
        fetch("./model_weights.json"),
        fetch("./sample_pets.json"),
      ]);
      if (!wResp.ok || !sResp.ok) throw new Error("Could not load static JSON artifacts.");
      state.weights = await wResp.json();
      const sJson = await sResp.json();
      state.samples = sJson.pets || [];
    } catch (err) {
      const hero = document.getElementById("hero-heading");
      if (hero) hero.textContent = "Serve this folder via any static web server to load model_weights.json";
      console.error(err);
      return;
    }

    for (const st of state.weights.lookups.states) state.stateMap[String(st.id)] = st.name;
    for (const br of state.weights.lookups.breeds) state.breedMap[String(br.id)] = br.name;

    populateDropdowns();
    state.queue = state.samples.map((p) => Object.assign({}, p));

    const vs = state.weights.validation_summary;
    const heroEce = document.getElementById("hero-ece");
    if (heroEce) heroEce.textContent = Number(vs.model_a_long_stay_ece).toFixed(3);
    const liftBadge = document.getElementById("sponsor-lift-badge");
    if (liftBadge) liftBadge.textContent = `+${Math.round(vs.model_b_lift_vs_static_rm50_pct)}% EV vs RM50`;

    renderPawFlagChips();
    renderGallery();
    renderCoachPetLinks();
    renderAuditSection();
    bindEvents();

    // Load highest-urgency pet first (PF-MY-002: 86.4% Critical, -9.2pp counterfactual)
    loadPetIntoApp(state.samples[0], true);
    renderCostCalculator();
    renderCommunityPanel();
    renderQueueTable();

    function petDisplayName(pet) {
      if (pet.Name && String(pet.Name).trim()) return String(pet.Name).trim();
      return pet.display_fallback || (state.lang === "bm" ? "Haiwan Tanpa Nama" : "Unnamed Rescue");
    }

    function formatAgeShort(months) {
      const m = Number(months || 0);
      if (m < 12) return state.lang === "bm" ? `${m} bln` : `${m} mo`;
      const yrs = m / 12;
      const num = m % 12 === 0 ? String(Math.round(yrs)) : yrs.toFixed(1);
      return state.lang === "bm" ? `${num} thn` : `${num} yrs`;
    }

    function tierClassKey(tier) {
      if (tier === "Critical") return "critical";
      if (tier === "High") return "high";
      if (tier === "Moderate") return "moderate";
      return "fast";
    }

    function medLabel(val) {
      const n = Number(val);
      if (state.lang === "bm") return n === 1 ? "Ya" : n === 2 ? "Belum" : "Tidak pasti";
      return n === 1 ? "Yes" : n === 2 ? "No" : "Unknown";
    }

    function populateDropdowns() {
      const stSel = document.getElementById("pet-state");
      stSel.innerHTML = "";
      for (const st of state.weights.lookups.states) {
        const opt = document.createElement("option");
        opt.value = String(st.id);
        opt.textContent = st.name;
        stSel.appendChild(opt);
      }
      refreshBreedDropdowns(1);
    }

    function refreshBreedDropdowns(speciesType, keepB1, keepB2) {
      const b1Sel = document.getElementById("pet-breed1");
      const b2Sel = document.getElementById("pet-breed2");
      const filtered = state.weights.lookups.breeds.filter((b) => b.type === Number(speciesType));
      b1Sel.innerHTML = "";
      b2Sel.innerHTML = '<option value="0">None / Single Breed</option>';
      for (const b of filtered) {
        const o1 = document.createElement("option");
        o1.value = String(b.id);
        o1.textContent = b.name;
        b1Sel.appendChild(o1);

        const o2 = document.createElement("option");
        o2.value = String(b.id);
        o2.textContent = b.name;
        b2Sel.appendChild(o2);
      }
      if (keepB1 && filtered.some((b) => String(b.id) === String(keepB1))) {
        b1Sel.value = String(keepB1);
      } else {
        b1Sel.value = Number(speciesType) === 1 ? "307" : "266";
      }
      if (keepB2 && filtered.some((b) => String(b.id) === String(keepB2))) {
        b2Sel.value = String(keepB2);
      } else {
        b2Sel.value = "0";
      }
    }

    function renderGallery() {
      const rail = document.getElementById("pet-gallery-rail");
      rail.innerHTML = "";
      rail.classList.toggle("expanded", state.galleryExpanded);

      const items = state.samples.map((pet) => {
        const res = scorePetProfile(pet, state.weights, { donor_segment: state.donorSegment }, null);
        return { pet, res };
      });

      const visible = items.filter(({ pet, res }) => {
        if (state.galleryFilter === "1") return Number(pet.Type) === 1;
        if (state.galleryFilter === "2") return Number(pet.Type) === 2;
        if (state.galleryFilter === "urgent") return res.pLongStay >= 0.70;
        return true;
      });

      for (const { pet, res } of visible) {
        const tierCls = tierClassKey(res.urgencyTier);
        const riskPct = Math.round(res.pLongStay * 100);
        const tierShort = res.urgencyTier === "Fast-Adopt" ? "Fast" : res.urgencyTier;
        const speciesTxt = Number(pet.Type) === 1 ? (state.lang === "bm" ? "Anjing" : "Dog") : (state.lang === "bm" ? "Kucing" : "Cat");
        const stateTxt = state.stateMap[String(pet.State)] || "Malaysia";
        const ms = res.donation.matchedMilestone;
        const msLabel = state.lang === "bm" ? ms.bm : ms.en;

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pet-tile" + (state.activeSampleId === pet.id ? " active" : "");
        btn.setAttribute("role", "listitem");
        btn.setAttribute("data-pet-id", pet.id);
        btn.innerHTML = `
          <div class="pet-tile-img-wrap">
            <img class="pet-tile-img" src="./${escapeHtml(pet.photo)}" alt="${escapeHtml(petDisplayName(pet))} — ${speciesTxt} in ${escapeHtml(stateTxt)}" loading="eager">
          </div>
          <div class="pet-tile-info">
            <div class="pet-tile-row1">
              <span class="pet-tile-name">${escapeHtml(petDisplayName(pet))}</span>
              <span class="pet-tile-risk ${tierCls}">${riskPct}% ${tierShort}</span>
            </div>
            <div class="pet-tile-meta">${speciesTxt} &middot; ${formatAgeShort(pet.Age)} &middot; ${escapeHtml(stateTxt)}</div>
            <div class="pet-tile-goal">RM ${ms.rm} ${escapeHtml(msLabel)}</div>
          </div>
        `;
        btn.addEventListener("click", () => {
          loadPetIntoApp(pet, true);
          showToast(`Loaded ${petDisplayName(pet)} (${riskPct}% ${res.urgencyTier})`);
        });
        rail.appendChild(btn);
      }

      const hint = document.getElementById("gallery-count-hint");
      if (hint) {
        hint.textContent =
          state.lang === "bm"
            ? `${visible.length} foto rasmi PetFinder.my · Klik haiwan untuk skor SHAP & tajaan`
            : `${visible.length} official PetFinder.my shelter photos · Click any pet to inspect`;
      }
    }

    function renderCoachPetLinks() {
      const wrap = document.getElementById("coach-pet-links");
      if (!wrap) return;
      wrap.innerHTML = "";
      for (const pet of state.samples.slice(0, 8)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "text-action";
        btn.textContent = petDisplayName(pet);
        btn.addEventListener("click", () => {
          loadPetIntoApp(pet, true);
          showToast(`Switched bio editor to ${petDisplayName(pet)}`);
        });
        wrap.appendChild(btn);
      }
    }

    function loadPetIntoApp(pet, loadItsPhoto) {
      state.activeSampleId = pet.id || null;
      state.currentPet = Object.assign({}, pet);

      document.getElementById("pet-name").value = pet.Name || "";
      document.getElementById("pet-type").value = String(pet.Type || 1);
      refreshBreedDropdowns(pet.Type || 1, pet.Breed1, pet.Breed2);
      document.getElementById("pet-age").value = String(pet.Age ?? 12);
      document.getElementById("pet-gender").value = String(pet.Gender || 1);
      document.getElementById("pet-state").value = String(pet.State || 41326);
      document.getElementById("pet-size").value = String(pet.MaturitySize || 2);
      document.getElementById("pet-fur").value = String(pet.FurLength || 1);

      const cCnt =
        pet.ColorCount ||
        Math.max(1, (Number(pet.Color1 || 1) !== 0 ? 1 : 0) + (Number(pet.Color2 || 0) !== 0 ? 1 : 0) + (Number(pet.Color3 || 0) !== 0 ? 1 : 0));
      document.getElementById("pet-colors").value = String(clamp(cCnt, 1, 3));
      document.getElementById("pet-vacc").value = String(pet.Vaccinated || 2);
      document.getElementById("pet-deworm").value = String(pet.Dewormed || 2);
      document.getElementById("pet-steril").value = String(pet.Sterilized || 2);
      document.getElementById("pet-health").value = String(pet.Health || 1);
      document.getElementById("pet-photos").value = String(pet.PhotoAmt ?? 1);
      document.getElementById("pet-fee").value = String(pet.Fee ?? 0);
      document.getElementById("pet-qty").value = String(pet.Quantity ?? 1);
      document.getElementById("pet-video").value = String(pet.VideoAmt ?? 0);
      document.getElementById("pet-desc").value = pet.Description || "";
      document.getElementById("coach-textarea").value = pet.Description || "";

      state.selectedAskRm = pet.care_milestone ? pet.care_milestone.rm : null;
      renderGallery();
      recomputeAll();

      if (loadItsPhoto && pet.photo) {
        const flags = pet.paw_flags ? Object.assign({}, pet.paw_flags) : null;
        loadRealPhotoUrl(
          `./${pet.photo}`,
          `${pet.photo} (${petDisplayName(pet)})`,
          flags,
          "active"
        );
      }
    }

    function readPetFromForm() {
      const base = state.currentPet || {};
      const cCnt = Number(document.getElementById("pet-colors").value || 1);
      return {
        id: state.activeSampleId || `CUSTOM-${Date.now().toString().slice(-4)}`,
        photo: base.photo || "assets/pets/ea159d8da-1.jpg",
        display_fallback: base.display_fallback || "",
        care_milestone: base.care_milestone || null,
        paw_flags: base.paw_flags || null,
        Name: document.getElementById("pet-name").value,
        Type: Number(document.getElementById("pet-type").value),
        Age: Number(document.getElementById("pet-age").value || 0),
        Breed1: Number(document.getElementById("pet-breed1").value || 307),
        Breed2: Number(document.getElementById("pet-breed2").value || 0),
        Gender: Number(document.getElementById("pet-gender").value || 1),
        ColorCount: cCnt,
        Color1: 1,
        Color2: cCnt >= 2 ? 2 : 0,
        Color3: cCnt >= 3 ? 7 : 0,
        MaturitySize: Number(document.getElementById("pet-size").value || 2),
        FurLength: Number(document.getElementById("pet-fur").value || 1),
        Vaccinated: Number(document.getElementById("pet-vacc").value || 2),
        Dewormed: Number(document.getElementById("pet-deworm").value || 2),
        Sterilized: Number(document.getElementById("pet-steril").value || 2),
        Health: Number(document.getElementById("pet-health").value || 1),
        Quantity: Number(document.getElementById("pet-qty").value || 1),
        Fee: Number(document.getElementById("pet-fee").value || 0),
        State: Number(document.getElementById("pet-state").value || 41326),
        PhotoAmt: Number(document.getElementById("pet-photos").value || 0),
        VideoAmt: Number(document.getElementById("pet-video").value || 0),
        Description: document.getElementById("pet-desc").value || "",
      };
    }

    function recomputeAll() {
      const pet = readPetFromForm();
      state.currentPet = pet;

      document.getElementById("photo-amt-val").textContent = String(pet.PhotoAmt);
      document.getElementById("fee-rm-val").textContent = `RM ${pet.Fee}`;
      const ageHint = document.getElementById("age-years-hint");
      ageHint.textContent = pet.Age >= 12 ? `(${(pet.Age / 12).toFixed(1)} yrs)` : `(${pet.Age} mo)`;

      const photoScoreVal = state.photoMetrics ? state.photoMetrics.pawScore : null;
      const triage = scorePetProfile(
        pet,
        state.weights,
        { donor_segment: state.donorSegment, is_payday_week: state.paydayWeek },
        photoScoreVal
      );
      const bio = analyzeBilingualBio(pet.Description, pet);
      state.lastTriage = triage;
      state.lastBio = bio;

      updateSpotlight(pet, triage, bio);
      renderTriageResults(triage, bio);
      renderDonationTiers(triage);
      renderCoachResults(bio, triage);
      renderShareCard();
    }

    function updateSpotlight(pet, triage, bio) {
      const photoSrc = `./${pet.photo || "assets/pets/ea159d8da-1.jpg"}`;
      const spImg = document.getElementById("spotlight-photo");
      if (spImg && spImg.getAttribute("src") !== photoSrc) spImg.src = photoSrc;

      const coachThumb = document.getElementById("coach-pet-thumb");
      if (coachThumb) coachThumb.src = photoSrc;
      const modalThumb = document.getElementById("modal-pet-thumb");
      if (modalThumb) modalThumb.src = photoSrc;

      const nameStr = petDisplayName(pet);
      const spTxt = Number(pet.Type) === 1 ? (state.lang === "bm" ? "Anjing" : "Dog") : (state.lang === "bm" ? "Kucing" : "Cat");
      const breedTxt = state.breedMap[String(pet.Breed1)] || "Mixed Breed";
      const stTxt = state.stateMap[String(pet.State)] || "Malaysia";
      const pct = Math.round(triage.pLongStay * 100);
      const tierCls = tierClassKey(triage.urgencyTier);

      document.getElementById("spotlight-name").textContent = nameStr;
      const urgEl = document.getElementById("spotlight-urgency-text");
      urgEl.textContent = `${pct}% ${triage.urgencyTier}`;
      urgEl.className = `urgency-text ${tierCls}`;

      document.getElementById("spotlight-facts").textContent = `${spTxt} · ${breedTxt} · ${formatAgeShort(pet.Age)} · ${stTxt}`;
      document.getElementById("spotlight-medical").textContent =
        state.lang === "bm"
          ? `Vaksin: ${medLabel(pet.Vaccinated)} · Ubat cacing: ${medLabel(pet.Dewormed)} · Mandul: ${medLabel(pet.Sterilized)} · Foto: ${pet.PhotoAmt}`
          : `Vaccinated: ${medLabel(pet.Vaccinated)} · Dewormed: ${medLabel(pet.Dewormed)} · Sterilized: ${medLabel(pet.Sterilized)} · Photos: ${pet.PhotoAmt}`;
      document.getElementById("spotlight-bio").textContent = pet.Description || "(No description entered yet)";

      document.getElementById("coach-pet-context").textContent =
        `${nameStr} (${spTxt}, ${stTxt}) · Long-stay risk ${pct}% · Live synced with 36-tree LightGBM`;
      document.getElementById("desc-word-badge").textContent = `${bio.wordCount} words`;
      document.getElementById("coach-counts").textContent = `${bio.wordCount} words · ${bio.charCount} chars`;
    }

    function renderTriageResults(triage, bio) {
      const pct = Math.round(triage.pLongStay * 100);
      const unPct = Math.round(triage.pUnadopted * 100);
      const tierCls = tierClassKey(triage.urgencyTier);
      const pScore = state.photoMetrics ? state.photoMetrics.readinessScore : 68;
      const combinedReady = Math.round((bio.totalScore + pScore) / 2);

      document.getElementById("hero-latency").textContent = `${triage.latencyMs.toFixed(2)} ms`;
      document.getElementById("kpi-long-stay").textContent = `${pct}%`;
      document.getElementById("mini-unadopted").textContent = `${unPct}%`;
      document.getElementById("mini-wait-days").textContent = `${triage.expectedDays} d`;
      document.getElementById("kpi-readiness").textContent = `${combinedReady}/100`;

      const meter = document.getElementById("risk-meter-fill");
      meter.style.width = `${clamp(pct, 2, 100)}%`;
      meter.style.backgroundColor =
        triage.urgencyTier === "Critical"
          ? "#b91c1c"
          : triage.urgencyTier === "High"
          ? "#d94e1f"
          : triage.urgencyTier === "Moderate"
          ? "#a16207"
          : "#15803d";

      const tierPill = document.getElementById("result-tier-pill");
      tierPill.textContent = `${triage.urgencyTier} Priority`;
      tierPill.className = `urgency-text ${tierCls}`;

      const name = petDisplayName(state.currentPet);
      const bucket = state.weights.lookups.speed_buckets[triage.speedClass];
      document.getElementById("result-headline").textContent =
        state.lang === "bm"
          ? `${name}: ${bucket.bm} (Kelas ${triage.speedClass})`
          : `${name}: ${bucket.en} (Class ${triage.speedClass})`;
      document.getElementById("result-summary").textContent =
        state.lang === "bm"
          ? `Skor kelajuan selanjar ${triage.speedCont.toFixed(2)}/4.00 · Kesediaan bio ${bio.totalScore}/100 · Foto ${pScore}/100.`
          : `Continuous speed score ${triage.speedCont.toFixed(2)}/4.00 · Bio readiness ${bio.totalScore}/100 · Photo readiness ${pScore}/100.`;

      // Exact Saabas SHAP Waterfall
      const list = state.wfGrouped ? triage.waterfallGrouped : triage.waterfallRaw;
      const topItems = list.slice(0, 7);
      const sumPP = list.reduce((acc, it) => acc + it.pp, 0);
      const maxAbs = Math.max(8, ...topItems.map((it) => Math.abs(it.pp)));

      document.getElementById("wf-meta").innerHTML = `
        <span>Base Prior: ${(triage.basePriorProb * 100).toFixed(1)}%</span>
        <span>Net Drivers: ${sumPP >= 0 ? "+" : ""}${sumPP.toFixed(1)} pp</span>
        <span>Calibrated Risk: ${(triage.pLongStay * 100).toFixed(1)}%</span>
      `;

      const wfEl = document.getElementById("waterfall-list");
      wfEl.innerHTML = "";
      for (const item of topItems) {
        if (Math.abs(item.pp) < 0.08) continue;
        const isRisk = item.pp >= 0;
        const widthPct = Math.min(48, (Math.abs(item.pp) / maxAbs) * 48);
        const leftPct = isRisk ? 50 : 50 - widthPct;
        const labelText = state.lang === "bm" ? item.bm : item.en;
        const row = document.createElement("div");
        row.className = "wf-row";
        row.innerHTML = `
          <div class="wf-label" title="${escapeHtml(labelText)}">
            ${escapeHtml(labelText)}
            ${!state.wfGrouped && item.value !== undefined ? `<small>(${Number(item.value).toFixed(item.value % 1 === 0 ? 0 : 2)})</small>` : ""}
          </div>
          <div class="wf-track" aria-hidden="true">
            <div class="wf-zero"></div>
            <div class="wf-bar ${isRisk ? "risk" : "protect"}" style="left:${leftPct.toFixed(1)}%;width:${Math.max(2, widthPct).toFixed(1)}%;"></div>
          </div>
          <div class="wf-delta ${isRisk ? "risk" : "protect"}">${isRisk ? "+" : ""}${item.pp.toFixed(1)} pp</div>
        `;
        wfEl.appendChild(row);
      }

      // Counterfactual What-If Strip
      const cf = triage.counterfactual;
      const cfText = document.getElementById("cf-text");
      const cfBtn = document.getElementById("btn-apply-cf");
      if (cf.actions.length > 0 && cf.deltaLongStayPP < -0.5) {
        cfText.innerHTML =
          `<strong>What-If Simulation:</strong> ${escapeHtml(cf.actions.join(" + "))} ` +
          `&rarr; cuts long-stay risk by <strong>${cf.deltaLongStayPP.toFixed(1)} pp</strong> ` +
          `(${Math.round(triage.pLongStay * 100)}% &rarr; ${Math.round(cf.cfLongStay * 100)}%, ` +
          `<strong>${cf.deltaDays} days</strong> faster).`;
        cfBtn.style.display = "inline-flex";
      } else {
        cfText.innerHTML =
          `<strong>Listing fields optimized.</strong> Controllable listing levers (photos, name, bio, fee) are strong. Remaining wait reflects structural shelter traits — ideal for micro-sponsorship.`;
        cfBtn.style.display = "none";
      }
    }

    function renderDonationTiers(triage) {
      const grid = document.getElementById("tier-grid");
      grid.innerHTML = "";
      const optRm = triage.donation.optimalTier.ask_rm;
      const defaultCareRm = triage.donation.matchedMilestone.rm;
      const activeRm = state.selectedAskRm || defaultCareRm || optRm;

      for (const t of triage.donation.tiers) {
        const isOpt = t.ask_rm === optRm;
        const isSel = t.ask_rm === activeRm;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tier-card" + (isSel ? " selected" : "");
        btn.innerHTML = `
          <div class="tier-rm">RM ${t.ask_rm}</div>
          <div class="tier-prob">${(t.p_donate * 100).toFixed(1)}% conv</div>
          <div class="tier-ev">EV RM ${t.expected_rm.toFixed(2)}</div>
          ${isOpt ? '<div class="tier-opt-tag">Top EV</div>' : ""}
        `;
        btn.addEventListener("click", () => {
          state.selectedAskRm = t.ask_rm;
          renderDonationTiers(triage);
        });
        grid.appendChild(btn);
      }

      const ms = triage.donation.matchedMilestone;
      const msDesc = state.lang === "bm" ? ms.bm : ms.en;
      const usdVal = (activeRm * state.weights.rm_to_usd).toFixed(2);
      document.getElementById("milestone-match-text").innerHTML =
        `<strong>RM ${activeRm} (~$${usdVal})</strong> &middot; ${escapeHtml(msDesc)} for ${escapeHtml(petDisplayName(state.currentPet))}`;
      document.getElementById("btn-sponsor-now").textContent =
        state.lang === "bm" ? `Taja RM ${activeRm} (Simulasi)` : `Sponsor RM ${activeRm} Now`;
      document.getElementById("modal-amount").value = String(activeRm);
    }

    function renderCoachResults(bio, triage) {
      document.getElementById("coach-detected-lang").textContent = `Detected: ${bio.language}`;
      const scoreEl = document.getElementById("coach-total-score");
      scoreEl.textContent = `${bio.totalScore} / 100`;
      scoreEl.style.color = bio.totalScore >= 75 ? "var(--positive)" : bio.totalScore >= 50 ? "var(--moderate)" : "var(--critical)";

      const axes = [
        { k: "warmth", en: "Warmth & Emotional Connection", bm: "Kemesraan & Hubungan Emosi" },
        { k: "clarity", en: "Clarity & Readability", bm: "Kejelasan & Struktur" },
        { k: "medical", en: "Medical / Vaccine / Spay Completeness", bm: "Kelengkapan Info Perubatan" },
        { k: "homeFit", en: "Home-Fit & Temperament Details", bm: "Kesesuaian Rumah & Perangai" },
        { k: "ctaLocation", en: "Call-to-Action & Malaysian Location", bm: "Seruan Tindakan & Lokasi" },
      ];

      const barsWrap = document.getElementById("coach-bars");
      barsWrap.innerHTML = "";
      for (const ax of axes) {
        const val = bio.scores[ax.k];
        const cls = val >= 72 ? "" : val >= 45 ? "mid" : "low";
        const row = document.createElement("div");
        row.innerHTML = `
          <div class="metric-row-top">
            <span>${state.lang === "bm" ? ax.bm : ax.en}</span>
            <span class="mono-val">${val}/100</span>
          </div>
          <div class="progress-track"><div class="progress-fill ${cls}" style="width:${val}%;"></div></div>
        `;
        barsWrap.appendChild(row);
      }

      const ul = document.getElementById("coach-checklist");
      ul.innerHTML = "";
      for (const item of bio.checklist) {
        const li = document.createElement("li");
        li.className = item.status;
        li.innerHTML = `<span class="status-tag">${item.status === "pass" ? "PASS" : "FIX"}</span><span>${escapeHtml(state.lang === "bm" ? item.bm : item.en)}</span>`;
        ul.appendChild(li);
      }

      const blankPet = Object.assign({}, state.currentPet, { Description: "" });
      const blankRes = scorePetProfile(blankPet, state.weights, { donor_segment: 1 }, null);
      const dPP = (triage.pLongStay - blankRes.pLongStay) * 100.0;
      document.getElementById("coach-ml-impact").innerHTML =
        `Listing clarity is now <strong>${bio.totalScore}/100 (${bio.language}, ${bio.wordCount} words)</strong>. ` +
        `Model A long-stay forecast: <strong>${(triage.pLongStay * 100).toFixed(1)}%</strong> ` +
        `(vs ${(blankRes.pLongStay * 100).toFixed(1)}% blank bio, <strong>${dPP >= 0 ? "+" : ""}${dPP.toFixed(1)} pp</strong> text-length shift). ` +
        `Pairing this bilingual bio with 5+ daylight photos delivers the full counterfactual adoption-speed boost.`;
    }

    // -----------------------------------------------------------------------
    // REAL-PHOTO HTML5 CANVAS PHOTO READINESS LAB (ZERO FAKE DRAWINGS!)
    // -----------------------------------------------------------------------

    function renderPawFlagChips() {
      const wrap = document.getElementById("paw-flag-chips");
      wrap.innerHTML = "";
      for (const fl of PAW_FLAG_LIST) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "flat-toggle" + (state.pawFlags[fl.key] ? " active" : "");
        btn.textContent = fl.label;
        btn.addEventListener("click", () => {
          state.pawFlags[fl.key] = state.pawFlags[fl.key] ? 0 : 1;
          btn.classList.toggle("active", Boolean(state.pawFlags[fl.key]));
          if (state.photoImageBitmap) analyzeLoadedCanvas(state.photoImageBitmap);
        });
        wrap.appendChild(btn);
      }
    }

    function updatePhotoPresetButtons(activeKey) {
      state.photoPresetKey = activeKey;
      document.querySelectorAll("[data-real-photo]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-real-photo") === activeKey);
      });
    }

    function loadRealPhotoUrl(url, labelText, flagsOverride, presetKey) {
      if (flagsOverride) {
        state.pawFlags = Object.assign({}, flagsOverride);
        renderPawFlagChips();
      }
      if (presetKey) updatePhotoPresetButtons(presetKey);
      state.photoSourceLabel = labelText || url;

      const img = new Image();
      img.onload = () => {
        state.photoImageBitmap = img;
        const srcEl = document.getElementById("photo-source-label");
        if (srcEl) srcEl.textContent = `Source: ${state.photoSourceLabel}`;
        analyzeLoadedCanvas(img);
      };
      img.onerror = () => {
        showToast("Could not load photo asset.");
      };
      img.src = url;
    }

    function analyzeLoadedCanvas(sourceImg) {
      const displayCanvas = document.getElementById("photo-canvas");
      const origW = sourceImg.naturalWidth || sourceImg.width;
      const origH = sourceImg.naturalHeight || sourceImg.height;

      const scale = Math.min(1, 256 / Math.max(origW, origH));
      const aw = Math.max(32, Math.round(origW * scale));
      const ah = Math.max(32, Math.round(origH * scale));
      const work = document.createElement("canvas");
      work.width = aw;
      work.height = ah;
      const wctx = work.getContext("2d", { willReadFrequently: true });
      wctx.drawImage(sourceImg, 0, 0, aw, ah);
      const imgData = wctx.getImageData(0, 0, aw, ah);

      const res = analyzeImagePixels(imgData.data, aw, ah, origW, origH, state.pawFlags, state.weights);
      state.photoMetrics = res;

      const dupMatch = state.community.seenHashes.find((h) => h !== res.dHash && hammingHex64(h, res.dHash) <= 5);
      const isExactDup = state.community.seenHashes.includes(res.dHash);
      if (!isExactDup && !dupMatch) {
        state.community.seenHashes.push(res.dHash);
        if (state.community.seenHashes.length > 40) state.community.seenHashes.shift();
        saveCommunityState();
      }

      const maxDispW = 640;
      const dispScale = Math.min(1, maxDispW / Math.max(origW, 1));
      displayCanvas.width = Math.max(240, Math.round(origW * dispScale));
      displayCanvas.height = Math.max(160, Math.round(origH * dispScale));
      const dctx = displayCanvas.getContext("2d");
      dctx.drawImage(sourceImg, 0, 0, displayCanvas.width, displayCanvas.height);

      if (document.getElementById("chk-canvas-overlay").checked) {
        const dw = displayCanvas.width;
        const dh = displayCanvas.height;
        dctx.strokeStyle = "rgba(255,255,255,0.45)";
        dctx.lineWidth = 1;
        dctx.beginPath();
        dctx.moveTo(dw / 3, 0); dctx.lineTo(dw / 3, dh);
        dctx.moveTo((2 * dw) / 3, 0); dctx.lineTo((2 * dw) / 3, dh);
        dctx.moveTo(0, dh / 3); dctx.lineTo(dw, dh / 3);
        dctx.moveTo(0, (2 * dh) / 3); dctx.lineTo(dw, (2 * dh) / 3);
        dctx.stroke();

        dctx.strokeStyle = res.metrics.frameScore >= 55 ? "#22c55e" : "#f59e0b";
        dctx.lineWidth = 2;
        dctx.setLineDash([6, 4]);
        dctx.strokeRect(dw * 0.22, dh * 0.18, dw * 0.56, dh * 0.64);
        dctx.setLineDash([]);
      }

      renderPhotoMetricsUI(res, Boolean(dupMatch));
      recomputeAll();
      renderCommunityPanel();
    }

    function renderPhotoMetricsUI(res, nearDuplicate) {
      const scoreEl = document.getElementById("photo-total-score");
      scoreEl.textContent = `${res.readinessScore} / 100`;
      scoreEl.style.color = res.readinessScore >= 72 ? "var(--positive)" : res.readinessScore >= 54 ? "var(--moderate)" : "var(--critical)";

      document.getElementById("photo-grade-badge").textContent = `Grade ${res.grade} · Model C Pawpularity ${res.pawScore}`;
      document.getElementById("photo-dhash-display").textContent =
        `dHash: ${res.dHash}` + (nearDuplicate ? " [Near-duplicate]" : " [Unique]");

      const m = res.metrics;
      const cards = [
        { lbl: "Resolution", val: `${m.width}x${m.height}` },
        { lbl: "Aspect Ratio", val: `${m.aspectRatio}:1` },
        { lbl: "Brightness", val: `${m.brightnessPct}%` },
        { lbl: "Contrast", val: `${m.contrastScore}/100` },
        { lbl: "Sharpness", val: `${m.sharpScore}/100` },
        { lbl: "Center Framing", val: `${m.frameScore}/100` },
      ];
      document.getElementById("photo-metrics-grid").innerHTML = cards
        .map((c) => `<div class="metric-box"><div class="metric-box-lbl">${c.lbl}</div><div class="metric-box-val">${c.val}</div></div>`)
        .join("");

      document.getElementById("photo-checklist").innerHTML = res.tips
        .map((t) => `<li class="${t.status}"><span class="status-tag">${t.status === "pass" ? "PASS" : "FIX"}</span><span>${escapeHtml(state.lang === "bm" ? t.bm : t.en)}</span></li>`)
        .join("");

      if (state.currentPet) {
        const cur = scorePetProfile(state.currentPet, state.weights, { donor_segment: state.donorSegment }, res.pawScore);
        const improvedPet = Object.assign({}, state.currentPet, { PhotoAmt: Math.max(5, Number(state.currentPet.PhotoAmt || 1)) });
        const imp = scorePetProfile(improvedPet, state.weights, { donor_segment: state.donorSegment }, Math.min(95, res.pawScore + 18));
        const deltaRm1k = (imp.donation.optimalTier.expected_rm - cur.donation.optimalTier.expected_rm) * 1000;
        document.getElementById("photo-fundraising-lift").innerHTML =
          `Improving photo clarity (+18 Pawpularity) &amp; uploading 5+ clear photos adds ` +
          `<strong>${deltaRm1k >= 0 ? "+" : ""}RM ${deltaRm1k.toFixed(0)}</strong> expected shelter funding per 1,000 pet views at $0.00 vision API cost.`;
      }
    }

    function renderShareCard() {
      const canvas = document.getElementById("share-card-canvas");
      if (!canvas || !state.currentPet || !state.lastTriage) return;
      const ctx = canvas.getContext("2d");
      const W = canvas.width;
      const H = canvas.height;
      const pet = state.currentPet;
      const tr = state.lastTriage;
      const ms = tr.donation.matchedMilestone;

      // Crisp solid editorial background
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);

      // Subtle top accent hairline
      ctx.fillStyle = "#d94e1f";
      ctx.fillRect(0, 0, W, 5);

      // Left real photo panel (clean 4:3 crop, 8px radius, ZERO overlays on photo!)
      ctx.save();
      ctx.fillStyle = "#141413";
      ctx.beginPath();
      ctx.roundRect(22, 24, 304, 312, 8);
      ctx.clip();
      if (state.photoImageBitmap) {
        const iw = state.photoImageBitmap.naturalWidth || state.photoImageBitmap.width;
        const ih = state.photoImageBitmap.naturalHeight || state.photoImageBitmap.height;
        const scale = Math.max(304 / iw, 312 / ih);
        const dw = iw * scale;
        const dh = ih * scale;
        ctx.drawImage(state.photoImageBitmap, 22 + (304 - dw) / 2, 24 + (312 - dh) / 2, dw, dh);
      }
      ctx.restore();

      // Right clean editorial typography block
      const rx = 350;
      ctx.fillStyle = tr.urgencyTier === "Critical" ? "#b91c1c" : tr.urgencyTier === "High" ? "#d94e1f" : "#1e3a5f";
      ctx.font = "700 12px system-ui, sans-serif";
      ctx.fillText(`PAWFUND / PETFINDER.MY  ·  ${tr.urgencyTier.toUpperCase()} (${Math.round(tr.pLongStay * 100)}% LONG-STAY)`, rx, 44);

      ctx.fillStyle = "#141413";
      ctx.font = "800 30px system-ui, sans-serif";
      ctx.fillText(petDisplayName(pet), rx, 86);

      const sp = Number(pet.Type) === 1 ? "Dog / Anjing" : "Cat / Kucing";
      const stName = state.stateMap[String(pet.State)] || "Malaysia";
      const brName = state.breedMap[String(pet.Breed1)] || "Mixed Breed";
      ctx.fillStyle = "#52524d";
      ctx.font = "600 15px system-ui, sans-serif";
      ctx.fillText(`${sp} · ${brName} · ${pet.Age} mo · ${stName}`, rx, 114);

      // Clean horizontal rule
      ctx.fillStyle = "#e5e5e0";
      ctx.fillRect(rx, 130, 386, 1);

      // Medical status line
      const medLine =
        `Vaccinated: ${medLabel(pet.Vaccinated)}   |   Dewormed: ${medLabel(pet.Dewormed)}   |   Sterilized: ${medLabel(pet.Sterilized)}`;
      ctx.fillStyle = "#1e3a5f";
      ctx.font = "600 12.5px system-ui, sans-serif";
      ctx.fillText(medLine, rx, 154);

      // Bilingual adoption / micro-sponsor copy
      ctx.fillStyle = "#141413";
      ctx.font = "600 14.5px system-ui, sans-serif";
      ctx.fillText(`Looking for a loving home or RM ${ms.rm} care sponsor.`, rx, 192);
      ctx.fillStyle = "#52524d";
      ctx.font = "500 13.5px system-ui, sans-serif";
      ctx.fillText(`Mencari keluarga penyayang atau tajaan RM ${ms.rm}.`, rx, 214);

      // Solid quiet stone milestone ledger box
      ctx.fillStyle = "#f7f7f5";
      ctx.strokeStyle = "#e5e5e0";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(rx, 236, 386, 72, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#141413";
      ctx.font = "700 14px system-ui, sans-serif";
      ctx.fillText(`Care Goal: RM ${ms.rm} — ${ms.en}`, rx + 14, 263);
      ctx.fillStyle = "#52524d";
      ctx.font = "500 13px system-ui, sans-serif";
      ctx.fillText(`Estimated Shelter Wait: ~${tr.expectedDays} days (${Math.round(tr.pUnadopted * 100)}% 100d+ risk)`, rx + 14, 290);

      ctx.fillStyle = "#767670";
      ctx.font = "600 10.5px monospace";
      ctx.fillText("100% Browser Canvas Card · $0 Server Cost · PetFinder.my AI Fur Good", rx, 334);
    }

    // -----------------------------------------------------------------------
    // Shelter Batch Queue + $0.00/mo Economics + Community Anti-Abuse + Audit
    // -----------------------------------------------------------------------

    function renderQueueTable() {
      const spFilter = document.getElementById("queue-filter-species").value;
      const tierFilter = document.getElementById("queue-filter-tier").value;
      const sortMode = document.getElementById("queue-sort").value;

      const enriched = state.queue.map((pet, idx) => {
        const res = scorePetProfile(pet, state.weights, { donor_segment: state.donorSegment }, null);
        const bio = analyzeBilingualBio(pet.Description, pet);
        return { pet, idx, res, bio };
      });

      const filtered = enriched.filter((item) => {
        if (spFilter !== "all" && String(item.pet.Type) !== spFilter) return false;
        if (tierFilter !== "all" && item.res.urgencyTier !== tierFilter) return false;
        return true;
      });

      filtered.sort((a, b) => {
        if (sortMode === "days_desc") return b.res.expectedDays - a.res.expectedDays;
        if (sortMode === "bio_asc") return a.bio.totalScore - b.bio.totalScore;
        if (sortMode === "ask_desc") return b.res.donation.optimalTier.expected_rm - a.res.donation.optimalTier.expected_rm;
        return b.res.pLongStay - a.res.pLongStay;
      });

      document.getElementById("queue-count-summary").textContent = `${filtered.length} / ${state.queue.length} pets shown`;

      const tbody = document.getElementById("queue-tbody");
      tbody.innerHTML = "";
      for (const item of filtered) {
        const { pet, idx, res, bio } = item;
        const topD = res.waterfallGrouped[0];
        const tierCls = tierClassKey(res.urgencyTier);
        const ms = res.donation.matchedMilestone;
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>
            <div class="queue-pet-cell">
              <img class="queue-thumb" src="./${escapeHtml(pet.photo || "assets/pets/ea159d8da-1.jpg")}" alt="${escapeHtml(petDisplayName(pet))}">
              <div>
                <strong>${escapeHtml(petDisplayName(pet))}</strong><br>
                <span style="font-size:0.74rem;color:var(--ink-muted);">${Number(pet.Type) === 1 ? "Dog" : "Cat"} &middot; ${escapeHtml(pet.id || "")}</span>
              </div>
            </div>
          </td>
          <td>${escapeHtml(state.stateMap[String(pet.State)] || String(pet.State))}</td>
          <td class="num">${pet.Age}m / ${pet.PhotoAmt}p</td>
          <td><span class="urgency-text ${tierCls}">${Math.round(res.pLongStay * 100)}% ${res.urgencyTier}</span></td>
          <td class="num">${res.expectedDays} d</td>
          <td class="num">${bio.totalScore}/100</td>
          <td class="num" style="color:var(--navy);font-weight:700;">RM ${ms.rm}</td>
          <td>${topD ? escapeHtml(`${topD.en} (${topD.pp >= 0 ? "+" : ""}${topD.pp.toFixed(1)}pp)`) : "--"}</td>
          <td class="num">
            <button type="button" class="btn-outline btn-xs" data-load-idx="${idx}">Inspect</button>
          </td>
        `;
        tbody.appendChild(tr);
      }

      tbody.querySelectorAll("[data-load-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const i = Number(btn.getAttribute("data-load-idx"));
          loadPetIntoApp(state.queue[i], true);
          switchTab("triage");
          showToast(`Loaded ${petDisplayName(state.queue[i])} into Triage`);
        });
      });
    }

    function renderCostCalculator() {
      const visitors = Number(document.getElementById("calc-visitors").value);
      const photos = Number(document.getElementById("calc-photos").value);
      const bios = Number(document.getElementById("calc-bios").value);
      const conv = Number(document.getElementById("calc-conv").value);

      document.getElementById("calc-visitors-val").textContent = visitors.toLocaleString();
      document.getElementById("calc-photos-val").textContent = String(photos);
      document.getElementById("calc-bios-val").textContent = String(bios);
      document.getElementById("calc-conv-val").textContent = `${conv.toFixed(1)}%`;

      const econ = computeDeploymentEconomics(visitors, photos, bios, conv, 42, state.weights.rm_to_usd);
      document.getElementById("cost-margin-badge").textContent = `${econ.stacks[0].netMarginPct}% Net Margin`;

      const maxCost = Math.max(10, ...econ.stacks.map((s) => s.monthlyInfraUsd));
      document.getElementById("cost-bars-container").innerHTML = econ.stacks
        .map((s) => {
          const wPct = s.monthlyInfraUsd === 0 ? 1.5 : clamp((s.monthlyInfraUsd / maxCost) * 100, 4, 100);
          return `
            <div>
              <div class="cost-bar-head">
                <span>${escapeHtml(s.name)}</span>
                <span class="mono-val">$${s.monthlyInfraUsd.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}/mo</span>
              </div>
              <div class="cost-bar-track"><div class="cost-bar-fill ${s.cssClass}" style="width:${wPct.toFixed(1)}%;"></div></div>
            </div>
          `;
        })
        .join("");

      document.getElementById("cost-table-body").innerHTML = econ.stacks
        .map(
          (s) => `
          <tr>
            <td><strong>${escapeHtml(s.name)}</strong></td>
            <td class="num" style="font-weight:700;color:${s.monthlyInfraUsd === 0 ? "var(--positive)" : "var(--ink)"};">$${s.monthlyInfraUsd.toFixed(2)}</td>
            <td class="num">$${s.costPer1kUsd.toFixed(2)}</td>
            <td class="num" style="font-weight:700;color:${s.netMarginPct >= 90 ? "var(--positive)" : s.netMarginPct >= 60 ? "var(--moderate)" : "var(--critical)"};">${s.netMarginPct}%</td>
          </tr>
        `
        )
        .join("");

      document.getElementById("cost-savings-meals").innerHTML =
        `<strong>$0.00/mo Shelter Dividend:</strong> Saves <strong>$${econ.annualSavedVsLlmUsd.toLocaleString()}/yr</strong> vs Cloud LLM APIs ` +
        `and <strong>$${econ.annualSavedVsGpuUsd.toLocaleString()}/yr</strong> vs Dedicated GPU — redirecting <strong>RM ${econ.annualSavedRm.toLocaleString()}/yr</strong> ` +
        `into <strong>${econ.mealsFunded.toLocaleString()} meal packs</strong> or <strong>${econ.vaccinesFunded.toLocaleString()} core vaccinations</strong>.`;
    }

    function renderCommunityPanel() {
      const c = state.community;
      document.getElementById("comm-points-badge").textContent = `${c.points} Rescue Pts`;
      document.getElementById("comm-guard-stats").textContent =
        `Rate Limit: ${c.sessionActions}/${c.maxSessionActions} · Unique dHashes: ${c.seenHashes.length} · Blocked: ${c.blockedDuplicates}`;
      document.getElementById("comm-ledger-list").innerHTML = c.ledger
        .slice(0, 10)
        .map((e) => `<li><strong>${escapeHtml(e.ts)}</strong><span>${escapeHtml(e.text)}</span></li>`)
        .join("");
    }

    function renderAuditSection() {
      const vs = state.weights.validation_summary;
      const dp = state.weights.data_provenance;
      const items = [
        { lbl: "PetFinder Rows", val: dp.adoption_n_rows.toLocaleString() },
        { lbl: "Unique Rescuers", val: dp.adoption_n_rescuers.toLocaleString() },
        { lbl: "Long-Stay AUC", val: vs.model_a_long_stay_auc.toFixed(4) },
        { lbl: "Unadopted AUC", val: vs.model_a_unadopted_auc.toFixed(4) },
        { lbl: "Platt OOF ECE", val: vs.model_a_long_stay_ece.toFixed(4) },
        { lbl: "Ordinal QWK", val: vs.model_a_adoption_qwk.toFixed(4) },
      ];
      document.getElementById("audit-metrics-grid").innerHTML = items
        .map((it) => `<div class="metric-box"><div class="metric-box-lbl">${it.lbl}</div><div class="metric-box-val">${it.val}</div></div>`)
        .join("");

      const bins = state.weights.empirical_benchmarks.oof_calibration_bins || [];
      document.getElementById("calib-chart").innerHTML = bins
        .map((b) => {
          const ph = Math.max(4, Math.round(b.pred_mean * 60));
          const ah = Math.max(4, Math.round(b.actual_rate * 60));
          return `
            <div class="calib-col" title="Bin ${Math.round(b.bin_lo * 100)}-${Math.round(b.bin_hi * 100)}%: Pred ${(b.pred_mean * 100).toFixed(1)}% vs Actual ${(b.actual_rate * 100).toFixed(1)}% (n=${b.count})">
              <div class="calib-bars">
                <div class="calib-pred" style="height:${ph}px;"></div>
                <div class="calib-act" style="height:${ah}px;"></div>
              </div>
              <div>${Math.round(b.pred_mean * 100)}/${Math.round(b.actual_rate * 100)}</div>
            </div>
          `;
        })
        .join("");
    }

    function switchTab(tabKey) {
      document.querySelectorAll(".nav-link").forEach((btn) => {
        const active = btn.getAttribute("data-tab") === tabKey;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `panel-${tabKey}`);
      });
      if (tabKey === "queue") renderQueueTable();
      if (tabKey === "photo") renderShareCard();
    }

    function setPersona(mode) {
      state.persona = mode;
      document.querySelectorAll("[data-persona]").forEach((btn) => {
        const act = btn.getAttribute("data-persona") === mode;
        btn.classList.toggle("active", act);
        btn.setAttribute("aria-pressed", act ? "true" : "false");
      });
      document.getElementById("pane-donor").classList.toggle("active", mode === "donor");
      document.getElementById("pane-rescuer").classList.toggle("active", mode === "rescuer");
    }

    function applyLanguage(lang) {
      state.lang = lang;
      document.documentElement.lang = lang === "bm" ? "ms" : "en";
      document.querySelectorAll("[data-lang]").forEach((btn) => {
        const isAct = btn.getAttribute("data-lang") === lang;
        btn.classList.toggle("active", isAct);
        btn.setAttribute("aria-pressed", isAct ? "true" : "false");
      });
      const dict = I18N[lang] || I18N.en;
      document.querySelectorAll("[data-i18n]").forEach((el) => {
        const k = el.getAttribute("data-i18n");
        if (dict[k]) el.textContent = dict[k];
      });
      renderGallery();
      recomputeAll();
      if (state.photoMetrics) renderPhotoMetricsUI(state.photoMetrics, false);
    }

    function bindEvents() {
      // Top navigation
      document.querySelectorAll(".nav-link").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
      });

      // Dual-Persona switch
      document.querySelectorAll("[data-persona]").forEach((btn) => {
        btn.addEventListener("click", () => {
          setPersona(btn.getAttribute("data-persona"));
          switchTab("triage");
        });
      });

      // Language switch
      document.querySelectorAll("[data-lang]").forEach((btn) => {
        btn.addEventListener("click", () => applyLanguage(btn.getAttribute("data-lang")));
      });

      // Gallery filters & horizontal controls
      document.querySelectorAll("[data-gallery-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.galleryFilter = btn.getAttribute("data-gallery-filter");
          document.querySelectorAll("[data-gallery-filter]").forEach((b) => {
            b.classList.toggle("active", b === btn);
          });
          renderGallery();
        });
      });

      const rail = document.getElementById("pet-gallery-rail");
      document.getElementById("btn-gallery-prev").addEventListener("click", () => {
        rail.scrollBy({ left: -680, behavior: "smooth" });
      });
      document.getElementById("btn-gallery-next").addEventListener("click", () => {
        rail.scrollBy({ left: 680, behavior: "smooth" });
      });
      document.getElementById("btn-gallery-toggle-all").addEventListener("click", (e) => {
        state.galleryExpanded = !state.galleryExpanded;
        e.target.textContent = state.galleryExpanded
          ? state.lang === "bm" ? "Tutup senarai" : "Compact strip"
          : state.lang === "bm" ? "Papar semua 12" : "Show all 12";
        renderGallery();
      });

      // Spotlight quick links
      document.getElementById("btn-jump-rescuer").addEventListener("click", () => setPersona("rescuer"));
      document.getElementById("btn-back-donor").addEventListener("click", () => setPersona("donor"));
      document.getElementById("btn-jump-coach").addEventListener("click", () => switchTab("coach"));
      document.getElementById("btn-jump-photo").addEventListener("click", () => switchTab("photo"));

      // Pet form live reactivity
      const form = document.getElementById("pet-form");
      form.addEventListener("input", (e) => {
        if (e.target.id === "pet-desc") {
          document.getElementById("coach-textarea").value = e.target.value;
        }
        recomputeAll();
      });
      form.addEventListener("change", (e) => {
        if (e.target.id === "pet-type") refreshBreedDropdowns(e.target.value);
        recomputeAll();
      });

      document.getElementById("coach-textarea").addEventListener("input", (e) => {
        document.getElementById("pet-desc").value = e.target.value;
        recomputeAll();
      });

      // Coach trait chips & templates
      document.querySelectorAll("#coach-trait-chips .flat-toggle").forEach((chip) => {
        chip.addEventListener("click", () => {
          const t = chip.getAttribute("data-trait");
          if (state.selectedTraits.has(t)) state.selectedTraits.delete(t);
          else state.selectedTraits.add(t);
          chip.classList.toggle("active", state.selectedTraits.has(t));
        });
      });

      function applyTemplate(mode) {
        const pet = readPetFromForm();
        const text = generateListingTemplate(
          pet,
          mode,
          Array.from(state.selectedTraits),
          state.stateMap[String(pet.State)],
          state.breedMap[String(pet.Breed1)]
        );
        document.getElementById("coach-textarea").value = text;
        document.getElementById("pet-desc").value = text;
        recomputeAll();
        showToast(mode === "bm" ? "Templat Bahasa Melayu digunakan & diskor semula." : `Applied ${mode.toUpperCase()} template & re-scored.`);
      }
      document.getElementById("btn-tpl-en").addEventListener("click", () => applyTemplate("en"));
      document.getElementById("btn-tpl-bm").addEventListener("click", () => applyTemplate("bm"));
      document.getElementById("btn-tpl-bi").addEventListener("click", () => applyTemplate("bilingual"));
      document.getElementById("btn-copy-bio").addEventListener("click", async () => {
        const txt = document.getElementById("coach-textarea").value;
        try {
          await navigator.clipboard.writeText(txt);
          showToast("Listing bio copied to clipboard.");
        } catch (_) {
          showToast("Select and copy the bio text above.");
        }
      });

      // Waterfall grouping toggle
      document.getElementById("btn-toggle-wf-mode").addEventListener("click", (e) => {
        state.wfGrouped = !state.wfGrouped;
        e.target.textContent = state.wfGrouped ? "Grouped Drivers" : "Raw 33 Features";
        recomputeAll();
      });

      // Apply counterfactual fixes
      document.getElementById("btn-apply-cf").addEventListener("click", () => {
        if (!state.lastTriage) return;
        loadPetIntoApp(state.lastTriage.counterfactual.suggestedPet, false);
        showToast("Applied counterfactual fixes & re-scored live.");
      });

      // Reset form
      document.getElementById("btn-reset-pet").addEventListener("click", () => {
        loadPetIntoApp(state.samples[0], true);
        showToast("Reset to default shelter profile.");
      });

      // Donor segment & payday
      document.getElementById("donor-segment").addEventListener("change", (e) => {
        state.donorSegment = Number(e.target.value);
        state.selectedAskRm = null;
        recomputeAll();
      });
      document.getElementById("donor-payday").addEventListener("change", (e) => {
        state.paydayWeek = Number(e.target.value);
        state.selectedAskRm = null;
        recomputeAll();
      });

      // Photo Lab real-photo comparison presets + local file upload
      document.querySelectorAll("[data-real-photo]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const key = btn.getAttribute("data-real-photo");
          if (key === "active" && state.currentPet && state.currentPet.photo) {
            loadRealPhotoUrl(
              `./${state.currentPet.photo}`,
              `${state.currentPet.photo} (${petDisplayName(state.currentPet)})`,
              state.currentPet.paw_flags ? Object.assign({}, state.currentPet.paw_flags) : null,
              "active"
            );
            return;
          }
          const preset = REAL_PHOTO_PRESETS[key];
          if (preset) {
            // Sync the matching real PetFinder pet profile so the Adoption Card photo & name match 100%!
            const matchedPet = state.samples.find((p) => p.id === preset.petId);
            if (matchedPet) {
              loadPetIntoApp(matchedPet, false);
            }
            loadRealPhotoUrl(`./${preset.src}`, preset.label, Object.assign({}, preset.flags), key);
          }
        });
      });

      const fi = document.getElementById("photo-file-input");
      fi.addEventListener("change", () => {
        if (fi.files && fi.files[0]) handlePhotoFile(fi.files[0]);
      });

      function handlePhotoFile(file) {
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
          state.photoImageBitmap = img;
          state.photoSourceLabel = `Local Upload (${file.name})`;
          document.getElementById("photo-source-label").textContent = `Source: ${state.photoSourceLabel}`;
          updatePhotoPresetButtons("");
          analyzeLoadedCanvas(img);
          URL.revokeObjectURL(url);
          showToast(`Analyzed ${file.name} locally on Canvas.`);
        };
        img.onerror = () => showToast("Could not decode image file.");
        img.src = url;
      }

      document.getElementById("chk-canvas-overlay").addEventListener("change", () => {
        if (state.photoImageBitmap) analyzeLoadedCanvas(state.photoImageBitmap);
      });

      document.getElementById("btn-download-card").addEventListener("click", () => {
        const canvas = document.getElementById("share-card-canvas");
        const link = document.createElement("a");
        const safeName = petDisplayName(state.currentPet).toLowerCase().replace(/[^a-z0-9]+/g, "-");
        link.download = `pawfund-adopt-${safeName}.png`;
        link.href = canvas.toDataURL("image/png");
        link.click();
        showToast("Downloaded bilingual adoption card PNG.");
      });

      // Queue actions
      function addCurrentToQueue() {
        const pet = readPetFromForm();
        const existingIdx = state.queue.findIndex((p) => p.id === pet.id);
        if (existingIdx >= 0) state.queue[existingIdx] = pet;
        else state.queue.unshift(pet);
        renderQueueTable();
        showToast(`Saved ${petDisplayName(pet)} to Shelter Batch Queue (${state.queue.length} pets).`);
      }
      document.getElementById("btn-add-to-queue").addEventListener("click", addCurrentToQueue);
      document.getElementById("btn-rescuer-add-queue").addEventListener("click", addCurrentToQueue);

      ["queue-filter-species", "queue-filter-tier", "queue-sort"].forEach((id) => {
        document.getElementById(id).addEventListener("change", renderQueueTable);
      });

      document.getElementById("btn-export-csv").addEventListener("click", () => {
        const csv = buildQueueCsv(state.queue, state.weights, state.stateMap);
        const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "pawfund_shelter_triage_queue.csv";
        a.click();
        showToast(`Exported ${state.queue.length} triaged pets to CSV.`);
      });

      document.getElementById("queue-csv-input").addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          const imported = parseSimpleCsv(reader.result);
          if (imported.length === 0) {
            showToast("No valid pet rows found in CSV.");
            return;
          }
          state.queue = imported.concat(state.queue);
          renderQueueTable();
          showToast(`Imported ${imported.length} shelter pets from CSV.`);
        };
        reader.readAsText(file);
      });

      // Cost calculator sliders
      ["calc-visitors", "calc-photos", "calc-bios", "calc-conv"].forEach((id) => {
        document.getElementById(id).addEventListener("input", renderCostCalculator);
      });

      // Community anti-abuse micro-actions
      document.querySelectorAll("[data-comm-action]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const action = btn.getAttribute("data-comm-action");
          const c = state.community;
          if (c.sessionActions >= c.maxSessionActions) {
            showToast("Anti-abuse guard: Session rate limit (10/10) reached.");
            return;
          }
          const pName = petDisplayName(state.currentPet);
          const ptsMap = { verify_bio: 15, verify_photo: 20, share_card: 25 };
          const labelMap = {
            verify_bio: `Verified EN/BM bio quality (${state.lastBio ? state.lastBio.totalScore : 0}/100) for ${pName}`,
            verify_photo: `Verified photo dHash ${state.photoMetrics ? state.photoMetrics.dHash.slice(0, 8) : "n/a"} for ${pName}`,
            share_card: `Logged bilingual share card outreach for ${pName}`,
          };

          if (action === "verify_photo" && state.photoMetrics) {
            const sig = `photo:${state.photoMetrics.dHash}`;
            if (c.ledger.some((x) => x.sig === sig)) {
              c.blockedDuplicates++;
              saveCommunityState();
              renderCommunityPanel();
              showToast("Anti-abuse dHash guard: Duplicate photo verification blocked.");
              return;
            }
            c.ledger.unshift({ ts: new Date().toLocaleTimeString(), kind: "verify", sig, text: `${labelMap[action]} (+${ptsMap[action]} pts)` });
          } else {
            c.ledger.unshift({ ts: new Date().toLocaleTimeString(), kind: "verify", text: `${labelMap[action]} (+${ptsMap[action]} pts)` });
          }

          c.sessionActions++;
          c.points += ptsMap[action];
          saveCommunityState();
          renderCommunityPanel();
          showToast(`Verified community action (+${ptsMap[action]} Rescue Pts).`);
        });
      });

      // 2-Click Sandbox Micro-Sponsorship Checkout Modal
      const modal = document.getElementById("checkout-modal");
      function openModal() {
        const pet = state.currentPet || {};
        document.getElementById("modal-pet-subtitle").textContent =
          `Simulated pledge for ${petDisplayName(pet)} (${state.stateMap[String(pet.State)] || "Malaysia"})`;
        modal.classList.add("open");
      }
      function closeModal() {
        modal.classList.remove("open");
      }
      document.getElementById("btn-sponsor-now").addEventListener("click", openModal);
      document.getElementById("btn-rescuer-sponsor").addEventListener("click", openModal);
      document.getElementById("btn-close-modal").addEventListener("click", closeModal);
      document.getElementById("btn-cancel-modal").addEventListener("click", closeModal);
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeModal();
      });
      document.getElementById("btn-confirm-pledge").addEventListener("click", () => {
        const donor = document.getElementById("modal-donor-name").value.trim() || "Kind Supporter";
        const amt = Number(document.getElementById("modal-amount").value || 50);
        const pName = petDisplayName(state.currentPet);
        state.community.ledger.unshift({
          ts: "Sandbox Pledge",
          kind: "pledge",
          text: `${donor} simulated RM ${amt} micro-sponsorship -> ${pName}`,
        });
        state.community.points += 30;
        saveCommunityState();
        renderCommunityPanel();
        closeModal();
        showToast(`Recorded simulated RM ${amt} sandbox pledge for ${pName}.`);
      });
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  return {
    extractAdoptionFeatures,
    evalCompactLgbmSaabas,
    estimateWaitDays,
    classifyUrgencyTier,
    scorePetProfile,
    analyzeBilingualBio,
    generateListingTemplate,
    analyzeImagePixels,
    hammingHex64,
    computeDeploymentEconomics,
    buildQueueCsv,
    parseSimpleCsv,
    initBrowserApp,
  };
});
