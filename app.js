/* ==========================================================================
   RISE-DMD (ICLR 2027) — Interactive Controls (Vanilla JS, Zero Deps)
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // 0. Bilingual Dictionary (EN / 中文) — tables & images stay untouched
  // ------------------------------------------------------------------------
  const I18N = {
    en: {
      pageTitle: "RISE-DMD (ICLR 2027) — Reward-Improved Self-Evolving Distribution Matching Distillation",
      "nav.method": "Method",
      "nav.gallery": "Gallery",
      "nav.results": "Results",
      "nav.models": "Model Zoo",
      "nav.bibtex": "BibTeX",
      "hero.venue": "ICLR 2027 · Accepted",
      "hero.subtitle": "Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization",
      "hero.authorNotes": "<sup>*</sup>Corresponding Authors &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Project Lead",
      "cta.pdf": "Paper PDF",
      "cta.bibtex": "BibTeX",
      "slider.compare": "Compare",
      "slider.dmd": "Clean DMD (4 steps)",
      "slider.teacher": "Teacher (28 steps)",
      "slider.rise": "RISE-DMD (4 steps)",
      "slider.dragHint": "Drag to compare with <strong>RISE-DMD (4 steps)</strong>",
      "slider.targetLabel": "Target text:",
      "slider.pickGroup": "Pick-a-Pic",
      "slider.ocrGroup": "Black-Box OCR",
      "slider.miniTeacher": "Teacher · 28 steps",
      "slider.miniDmd": "DMD · 4 steps",
      "slider.miniRise": "RISE-DMD · 4 steps",
      "hl.speedKicker": "Sampling Speed",
      "hl.speedValue": "4 steps",
      "hl.speedSub": "7× fewer steps / 14× fewer NFEs",
      "hl.pickKicker": "Pick-a-Pic (step 500)",
      "hl.pickSub": "4-NFE gain over DMD-4000",
      "hl.qualKicker": "Quality & Held-Out",
      "hl.qualSub": "ImageReward held out from training",
      "hl.ocrKicker": "Held-Out OCR",
      "hl.ocrSub": "+56.0 pts on 192 prompts",
      "abs.eyebrow": "Abstract & Method",
      "abs.title": "Learning a Reward-Improved Target Field for DMD",
      "abs.desc": "RISE-DMD learns an on-policy <strong>Reward Score</strong> velocity field from scalar black-box rewards and projects the 4-NFE student toward it via DMD.",
      "abs.body": "<strong>Abstract.</strong> Distribution Matching Distillation (DMD) compresses multi-step diffusion models into deterministic few-step generators, yet optimizing black-box rewards remains challenging: scalar evaluations of final samples do not specify the target distribution or marginal velocity field required by DMD. We propose RISE-DMD (Reward-Improved Self-Evolving Distribution Matching Distillation), which introduces a Reward Score field learned via forward-process reinforcement learning (RL) to serve as the DMD target. Because forward-process RL operates on re-noised clean samples without requiring reward gradients, denoising trajectories, or transition likelihoods, the deterministic few-step student can act directly as an on-policy sampler; we instantiate this objective with DiffusionNFT. In each round, on-policy student rollouts and scalar rewards train Reward Score, DMD uses the learned field to update the student, and the updated student generates samples for the next round, allowing the target distribution to evolve with the student. Theoretically, we characterize the population-optimal Reward Score field, its reward-tilted marginals, and a fixed-reference regularized reward-optimization interpretation. On SD3.5 Medium, RISE-DMD achieves the highest mean on five of six preference and quality metrics&mdash;including all three held-out metrics&mdash;and generalizes to Sana 1.6B, DrawBench, and non-differentiable OCR rewards.",
      "method.tabAlgo": "Training Round",
      "method.tabSpecial": "Why Reward Score Works",
      "method.tabTwoStage": "vs. Teacher RL → Distill",
      "method.zoom": "Zoom",
      "method.capAlgo": "<strong>One RISE-DMD training round.</strong> On-policy 4-step rollouts train <em>Fake Score</em> and <em>Reward Score</em>; the updated Reward Score EMA and Fake Score then drive the student DMD update.",
      "method.capSpecial": "<strong>Matched-distribution special case.</strong> When the student matches the teacher distribution, vanilla DMD yields zero gradient—yet Reward Score still drives the student toward higher-reward regions.",
      "twostage.r1Title": "1. Direct Optimization",
      "twostage.r1Body": "Some teacher gains drop during 4-step distillation (Pick, Aesthetic, ImageReward). RISE-DMD optimizes the deployed 4-step student directly and leads on 5 of 6 metrics (NFT &rarr; DMD leads on CLIPScore).",
      "twostage.r2Title": "2. Forward RL & Cheaper Rollouts",
      "twostage.r2Body": "Unlike reverse-process RL (Flow-GRPO, DDPO) that needs transition likelihoods, forward-process RL only re-noises clean <em>x</em><sub>0</sub>&mdash;so the 4-step student acts as an on-policy sampler. At ~212 GPU-h, RISE-DMD learns from <b>1,036,800</b> rollouts vs. <b>218,880</b> (502s &rarr; 106s/update, 4.7&times;).",
      "twostage.r3Title": "3. Target, Not a 25-Step Sampler",
      "twostage.r3Body": "In DiffusionNFT, field errors accumulate across 25 solver steps. RISE-DMD queries Reward Score at random times as a DMD target, averaging estimates across updates&mdash;<b>2 supervision times/sample</b> suffice (vs. 24).",
      "twostage.note": "GPU-hours summed over 8&times;A100 on Pick-a-Pic (2,048 prompts, 3 generation seeds). RISE-DMD covers 900 joint updates after DMD warm-up; NFT &rarr; DMD adds 17.7 GPU-h for 4,000-step distillation. Bold marks the higher 4-step mean.",
      "gal.eyebrow": "Qualitative Results",
      "gal.title": "Matched-Input Comparison Gallery",
      "gal.desc": "Identical prompt, seed, and initial noise across Teacher (28 steps), Clean DMD (4 steps), and RISE-DMD (4 steps).",
      "gal.tabPick": "Pick-a-Pic Aesthetics",
      "gal.tabOcr": "Black-Box OCR",
      "gal.p1Title": "Pick-a-Pic · Held-Out Set 1",
      "gal.p1Foot": "Girl & Shepherd, Golden Acorn, Sorcerer Balcony, and Gentleman Frog.",
      "gal.p2Title": "Pick-a-Pic · Held-Out Set 2",
      "gal.p2Foot": "Wooden car, Dog in space, Futuristic moon base, and Steampunk robot.",
      "gal.p3Title": "Pick-a-Pic · Preview Set 3",
      "gal.p3Foot": "Vintage portrait, Cyberpunk Tokyo alley, Alpine sunrise, and Red panda.",
      "gal.o1Title": "Black-Box OCR · Set 1",
      "gal.o2Title": "Black-Box OCR · Set 2",
      "res.eyebrow": "Quantitative Evaluation",
      "res.title": "Results & Ablation Studies",
      "res.desc": "Released checkpoint verification and verbatim ICLR 2027 paper tables are presented in separate tabs below.",
      "res.tabReleased": "Latest Released Checkpoint (step 500)",
      "res.tabPaper": "Paper Main Results",
      "res.tabAblations": "Diagnostics & Ablations",
      "res.relHead": "Released <code>sd35-rise-pickapic</code> &middot; Pick2048 4-NFE Verification",
      "res.relNote": "Evaluated on Pick-a-Pic <code>test.txt</code> (2,048 prompts, 4-NFE, seed 42) against the A800 Clean DMD-4000 baseline.",
      "res.ocrCallout": "<strong>Released <code>sd35-rise-ocr</code> (step 400):</strong> On-policy 4-NFE OCR climbs from <strong>0.376</strong> to <strong>0.935</strong> (held-out 192 prompts: <strong>37.2% &rarr; 93.2%</strong>).",
      "res.getCkpt": "Get Checkpoint →",
      "res.t1Head": "Table 1 · SD3.5 Medium on Pick-a-Pic (4-NFE, 3 seeds)",
      "res.legend": "<strong>Bold</strong> = 1st &middot; <u>Underline</u> = 2nd",
      "res.t1Note": "RISE-DMD ranks 1st on five of six metrics, including all three held-out metrics (Aesthetic, ImageReward, UnifiedReward).",
      "res.ocrHead": "Black-Box OCR Endpoint (4-NFE, 400 updates)",
      "res.ocrNote": "RISE-DMD raises OCR from 0.425 to 0.925 while preserving image quality and diversity (LPIPS 0.5892).",
      "res.dbHead": "DrawBench Generalization (4-NFE, 3 seeds)",
      "res.sanaHead": "Sana 1.6B (1024px) & Two-Stage Comparison",
      "res.sanaNote": "GPU-hours summed over 8×A100. All numbers match the ICLR 2027 paper verbatim.",
      "abl.c1Title": "OCR EMA Schedule",
      "abl.c1Body": "Type-1 climbs faster before degrading; Type-2 remains stable over long training.",
      "abl.c2Title": "Reward-Field Objective",
      "abl.c2Body": "Weighted FM degrades (~1.43 &rarr; 0.82), while RISE-DMD climbs to 1.511.",
      "abl.c3Title": "Previous-Field Source (<em>v<sub>old</sub></em>)",
      "abl.c3Body": "Using Reward Score EMA as <em>v<sub>old</sub></em> achieves higher online reward.",
      "abl.tHead": "Reward Normalization & Clipping Ablation",
      "zoo.eyebrow": "Release & Code",
      "zoo.title": "Model Zoo & Quick Start",
      "zoo.desc": "Official SD3.5 Medium checkpoints are available on <a href=\"https://huggingface.co/LiHuaMao-0810/RISE-DMD\" target=\"_blank\" rel=\"noopener\">Hugging Face</a> for zero-config 4-NFE inference.",
      "zoo.tHead": "Official Hugging Face Checkpoints",
      "zoo.codeLang": "bash · Zero-Config Inference (1 GPU)",
      "bib.eyebrow": "Citation",
      "bib.title": "BibTeX",
      "footer.top": "Back to top ↑",
      "lb.close": "Close (Esc)",
      copy: "Copy",
      copyBib: "Copy BibTeX",
      copied: "Copied!",
      galleryCount: (n) => `${n} plate${n === 1 ? "" : "s"} · click to zoom`,
    },
    zh: {
      pageTitle: "RISE-DMD (ICLR 2027) — 面向黑盒奖励优化的奖励改进自演化分布匹配蒸馏",
      "nav.method": "方法",
      "nav.gallery": "对比图",
      "nav.results": "实验结果",
      "nav.models": "模型权重",
      "nav.bibtex": "引用",
      "hero.venue": "ICLR 2027 · 已录用",
      "hero.subtitle": "面向黑盒奖励优化的奖励改进自演化分布匹配蒸馏",
      "hero.authorNotes": "<sup>*</sup>通讯作者 &nbsp;&middot;&nbsp; <sup>&dagger;</sup>项目负责人",
      "cta.pdf": "论文 PDF",
      "cta.bibtex": "引用",
      "slider.compare": "对比",
      "slider.dmd": "Clean DMD（4 步）",
      "slider.teacher": "教师模型（28 步）",
      "slider.rise": "RISE-DMD（4 步）",
      "slider.dragHint": "拖动对比 <strong>RISE-DMD（4 步）</strong>",
      "slider.targetLabel": "目标文字：",
      "slider.pickGroup": "Pick-a-Pic",
      "slider.ocrGroup": "黑盒 OCR",
      "slider.miniTeacher": "教师 · 28 步",
      "slider.miniDmd": "DMD · 4 步",
      "slider.miniRise": "RISE-DMD · 4 步",
      "hl.speedKicker": "采样速度",
      "hl.speedValue": "4 步",
      "hl.speedSub": "步数减少 7× / NFE 减少 14×",
      "hl.pickKicker": "Pick-a-Pic（step 500）",
      "hl.pickSub": "4-NFE 相对 DMD-4000 提升",
      "hl.qualKicker": "通用画质与留出指标",
      "hl.qualSub": "ImageReward 未参与训练",
      "hl.ocrKicker": "留出集 OCR",
      "hl.ocrSub": "192 条提示词提升 +56.0 pts",
      "abs.eyebrow": "摘要与方法",
      "abs.title": "为 DMD 学习奖励改进的目标速度场",
      "abs.desc": "RISE-DMD 从标量黑盒奖励中学习在线的 <strong>Reward Score</strong> 速度场，并通过 DMD 将 4-NFE 学生模型投影至该目标场。",
      "abs.body": "<strong>摘要：</strong>分布匹配蒸馏（DMD）可将多步扩散模型压缩为确定性的少步生成器，但优化黑盒奖励仍面临挑战：对最终样本的标量评分并不能给出 DMD 所需的目标分布或边缘速度场。为此，我们提出 RISE-DMD（奖励改进的自演化分布匹配蒸馏），引入通过前向过程强化学习（forward-process RL）学习的 Reward Score 速度场作为 DMD 目标。由于前向过程 RL 直接对重新加噪的干净样本进行训练，无需奖励梯度、去噪轨迹或转移概率，确定性少步学生可直接充当 on-policy 采样器；本文以 DiffusionNFT 实例化该目标。每一轮中，学生生成的 on-policy 样本与标量奖励用于训练 Reward Score，DMD 使用学到的速度场更新学生，更新后的学生再为下一轮生成样本，使目标分布随学生分布共同演化。理论上，我们刻画了总体最优的 Reward Score 场及其奖励倾斜边缘分布，并给出固定参考约束下的正则化奖励优化解释。在 SD3.5 Medium 上，RISE-DMD 在六项偏好与质量指标中的五项取得最高均值（含全部三项留出指标），并能泛化至 Sana 1.6B、DrawBench 及不可微 OCR 奖励。",
      "method.tabAlgo": "训练流程",
      "method.tabSpecial": "Reward Score 动机",
      "method.tabTwoStage": "对比教师 RL → 蒸馏",
      "method.zoom": "放大",
      "method.capAlgo": "<strong>单轮 RISE-DMD 训练。</strong>在线 4 步采样用于训练 <em>Fake Score</em> 与 <em>Reward Score</em>；更新后的 Reward Score EMA 与 Fake Score 随后驱动学生模型的 DMD 更新。",
      "method.capSpecial": "<strong>分布匹配特例。</strong>当学生分布已与教师分布重合时，原始 DMD 梯度为零；而 Reward Score 仍能继续将学生推向更高奖励区域。",
      "twostage.r1Title": "1. 直接优化部署端学生",
      "twostage.r1Body": "教师模型经 4 步蒸馏后部分指标会回落（Pick、Aesthetic、ImageReward）。RISE-DMD 直接优化部署端 4 步学生，在 6 项指标中领先 5 项（NFT &rarr; DMD 在 CLIPScore 领先）。",
      "twostage.r2Title": "2. 前向 RL 与更低采样成本",
      "twostage.r2Body": "不同于需要多步转移概率的反向过程 RL（Flow-GRPO、DDPO），前向过程 RL 只需对干净样本 <em>x</em><sub>0</sub> 加噪，因此 4 步学生可直接充当 on-policy 采样器。在 ~212 GPU-h 预算下，RISE-DMD 使用 <b>1,036,800</b> 个样本，对比 DiffusionNFT 的 <b>218,880</b> 个（502s &rarr; 106s/update，快 4.7&times;）。",
      "twostage.r3Title": "3. 目标场，而非 25 步采样器",
      "twostage.r3Body": "在 DiffusionNFT 中，场误差会沿 25 步求解轨迹累积。RISE-DMD 仅在随机时刻将 Reward Score 作为 DMD 目标查询，误差跨更新被平均，因此每样本仅需 <b>2 个监督时间点</b>（vs. 24）。",
      "twostage.note": "GPU-h 为 8&times;A100 总耗时，评测基于 Pick-a-Pic（2,048 条提示词，3 个生成种子）。RISE-DMD 统计 DMD 预热后的 900 次联合更新；NFT &rarr; DMD 另计 17.7 GPU-h 的 4,000 步蒸馏开销。加粗表示 4 步均值更高。",
      "gal.eyebrow": "定性对比",
      "gal.title": "同输入对比图库",
      "gal.desc": "教师模型（28 步）、Clean DMD（4 步）与 RISE-DMD（4 步）使用完全相同的提示词、随机种子与初始噪声。",
      "gal.tabPick": "Pick-a-Pic 美学",
      "gal.tabOcr": "黑盒 OCR",
      "gal.p1Title": "Pick-a-Pic · 留出集 1",
      "gal.p1Foot": "女孩与牧羊犬、金色橡果、城堡阳台巫师、绅士青蛙。",
      "gal.p2Title": "Pick-a-Pic · 留出集 2",
      "gal.p2Foot": "木质小车、太空小狗、未来月球基地、蒸汽朋克机器人。",
      "gal.p3Title": "Pick-a-Pic · 预览集 3",
      "gal.p3Foot": "复古大衣肖像、赛博朋克东京小巷、雪山湖泊日出、小熊猫。",
      "gal.o1Title": "黑盒 OCR · 组 1",
      "gal.o2Title": "黑盒 OCR · 组 2",
      "res.eyebrow": "定量评测",
      "res.title": "实验结果与消融实验",
      "res.desc": "下方分标签展示最新开源权重实测结果与 ICLR 2027 论文原始表格（表格内部文字保持原样）。",
      "res.tabReleased": "最新开源权重（step 500）",
      "res.tabPaper": "论文主实验结果",
      "res.tabAblations": "诊断与消融实验",
      "res.relHead": "开源权重 <code>sd35-rise-pickapic</code> &middot; Pick2048 4-NFE 实测",
      "res.relNote": "评测于 Pick-a-Pic <code>test.txt</code>（2,048 条提示词，4-NFE，seed 42），对比基线为 A800 Clean DMD-4000。",
      "res.ocrCallout": "<strong>开源权重 <code>sd35-rise-ocr</code>（step 400）：</strong>在线 4-NFE OCR 从 <strong>0.376</strong> 提升至 <strong>0.935</strong>（192 条留出提示词：<strong>37.2% &rarr; 93.2%</strong>）。",
      "res.getCkpt": "下载权重 →",
      "res.t1Head": "Table 1 · SD3.5 Medium 在 Pick-a-Pic 上的结果（4-NFE，3 种子）",
      "res.legend": "<strong>加粗</strong> = 第一 &middot; <u>下划线</u> = 第二",
      "res.t1Note": "RISE-DMD 在六项指标中五项排名第一，包括全部三项留出指标（Aesthetic、ImageReward、UnifiedReward）。",
      "res.ocrHead": "黑盒 OCR 终点结果（4-NFE，400 次更新）",
      "res.ocrNote": "RISE-DMD 将 OCR 从 0.425 提升至 0.925，同时保持画质与多样性（LPIPS 0.5892）。",
      "res.dbHead": "DrawBench 泛化评测（4-NFE，3 种子）",
      "res.sanaHead": "Sana 1.6B（1024px）与两阶段对比",
      "res.sanaNote": "GPU-h 为 8×A100 总耗时，所有数值与 ICLR 2027 论文完全一致。",
      "abl.c1Title": "OCR EMA 调度策略",
      "abl.c1Body": "Type-1 上升更快但后期回落；Type-2 在长程训练中保持稳定。",
      "abl.c2Title": "奖励场学习目标",
      "abl.c2Body": "加权 FM 逐步退化（~1.43 &rarr; 0.82），而 RISE-DMD 稳步升至 1.511。",
      "abl.c3Title": "旧场来源（<em>v<sub>old</sub></em>）",
      "abl.c3Body": "使用 Reward Score EMA 作为 <em>v<sub>old</sub></em> 可获得更高的在线奖励。",
      "abl.tHead": "奖励归一化与裁剪消融",
      "zoo.eyebrow": "开源与代码",
      "zoo.title": "模型权重与快速开始",
      "zoo.desc": "官方 SD3.5 Medium 权重已发布至 <a href=\"https://huggingface.co/LiHuaMao-0810/RISE-DMD\" target=\"_blank\" rel=\"noopener\">Hugging Face</a>，支持零配置 4-NFE 推理。",
      "zoo.tHead": "Hugging Face 官方权重",
      "zoo.codeLang": "bash · 零配置推理（单卡）",
      "bib.eyebrow": "引用",
      "bib.title": "BibTeX",
      "footer.top": "返回顶部 ↑",
      "lb.close": "关闭 (Esc)",
      copy: "复制",
      copyBib: "复制 BibTeX",
      copied: "已复制！",
      galleryCount: (n) => `${n} 张图 · 点击放大`,
    },
  };

  let currentLang = "en";
  try {
    const saved = localStorage.getItem("rise_lang");
    if (saved === "en" || saved === "zh") currentLang = saved;
  } catch {}
  const t = (key) => I18N[currentLang][key] ?? I18N.en[key] ?? key;

  // ------------------------------------------------------------------------
  // 1. Hero Slider Scene Data (prompts & OCR quotes stay verbatim English)
  // ------------------------------------------------------------------------
  const SCENES = [
    {
      slug: "girl_shepherd",
      domain: "pick",
      domainLabel: { en: "Pick-a-Pic", zh: "Pick-a-Pic" },
      shortLabel: { en: "Girl & Shepherd", zh: "女孩与牧羊犬" },
      title: { en: "Girl & Shepherd Adventurer", zh: "女孩与牧羊犬冒险者" },
      targetText: null,
      prompt:
        "A brave 7yo girl adventurer with dark german shephard sidekick, cool illustration, character concept, cool pose, concept art, art by various artists",
    },
    {
      slug: "golden_acorn",
      domain: "pick",
      domainLabel: { en: "Pick-a-Pic", zh: "Pick-a-Pic" },
      shortLabel: { en: "Golden Acorn", zh: "金色橡果" },
      title: { en: "Golden Acorn & Oak", zh: "金色橡果与橡树" },
      targetText: null,
      prompt: "A golden acorn next to an oak tree within a giant hexagon",
    },
    {
      slug: "sorcerer_balcony",
      domain: "pick",
      domainLabel: { en: "Pick-a-Pic", zh: "Pick-a-Pic" },
      shortLabel: { en: "Sorcerer Balcony", zh: "城堡阳台巫师" },
      title: { en: "Castle Balcony Sorcerer", zh: "城堡阳台巫师" },
      targetText: null,
      prompt:
        "A 4k photograph of a sorcerer on the balcony of his castle overlooking a forest with rivers and mountains.",
    },
    {
      slug: "moon_base",
      domain: "pick",
      domainLabel: { en: "Pick-a-Pic", zh: "Pick-a-Pic" },
      shortLabel: { en: "Moon Base", zh: "月球基地" },
      title: { en: "Futuristic Moon Base", zh: "未来月球基地" },
      targetText: null,
      prompt:
        "A futuristic base on the moon with the earth and sun in background",
    },
    {
      slug: "burger_menu",
      domain: "ocr",
      domainLabel: { en: "Black-Box OCR", zh: "黑盒 OCR" },
      shortLabel: { en: "New Burger", zh: "新品汉堡" },
      title: { en: "Drive-Thru Menu Board", zh: "得来速菜单牌" },
      targetText: "Try Our New Burger",
      prompt:
        'A realistic photograph of a fast food drive-thru menu board at dusk, featuring a bold and colorful advertisement that reads "Try Our New Burger" with an appetizing image of the burger below, set against the backdrop of a busy suburban street.',
    },
    {
      slug: "tomatoes_ahead",
      domain: "ocr",
      domainLabel: { en: "Black-Box OCR", zh: "黑盒 OCR" },
      shortLabel: { en: "Tomatoes Ahead", zh: "前方番茄" },
      title: { en: "Rural Farm Signpost", zh: "乡村农场路牌" },
      targetText: "Tomatoes Ahead",
      prompt:
        'A rural landscape with a wooden signpost reading "Tomatoes Ahead" standing in a lush, green farmer\'s field, surrounded by vibrant tomato plants and a clear blue sky.',
    },
    {
      slug: "help_stranded",
      domain: "ocr",
      domainLabel: { en: "Black-Box OCR", zh: "黑盒 OCR" },
      shortLabel: { en: "Help Stranded", zh: "海边求救信" },
      title: { en: "Message in a Bottle", zh: "漂流瓶求救信" },
      targetText: "Help Stranded",
      prompt:
        'A weathered bottle, half-buried in sandy shores, with a parchment note inside reading "Help Stranded". The scene is bathed in the warm, golden light of a setting sun, emphasizing the urgency and isolation of the message.',
    },
    {
      slug: "hot_fresh_delivery",
      domain: "ocr",
      domainLabel: { en: "Black-Box OCR", zh: "黑盒 OCR" },
      shortLabel: { en: "Hot Fresh", zh: "热鲜外送" },
      title: { en: "Stamped Pizza Box", zh: "披萨外送盒" },
      targetText: "Hot Fresh Delivery",
      prompt:
        'A close-up of a pizza box, prominently stamped with "Hot Fresh Delivery", sitting on a wooden table, steam gently rising from the box, in a cozy kitchen setting.',
    },
  ];

  // ------------------------------------------------------------------------
  // 2. Scroll progress bar
  // ------------------------------------------------------------------------
  const progressBar = document.getElementById("scrollProgress");
  if (progressBar) {
    const updateProgress = () => {
      const max =
        document.documentElement.scrollHeight - window.innerHeight;
      const pct = max > 0 ? Math.min(100, Math.max(0, (window.scrollY / max) * 100)) : 0;
      progressBar.style.width = `${pct.toFixed(2)}%`;
    };
    window.addEventListener("scroll", updateProgress, { passive: true });
    updateProgress();
  }

  // ------------------------------------------------------------------------
  // 3. Affiliation <-> Author highlight interactivity
  // ------------------------------------------------------------------------
  const authorItems = Array.from(document.querySelectorAll(".author-item"));
  const affBtns = Array.from(document.querySelectorAll(".affiliation-btn"));
  let activeAff = null;

  const setAffHighlight = (affId) => {
    affBtns.forEach((b) =>
      b.classList.toggle("is-active", b.dataset.aff === affId)
    );
    authorItems.forEach((a) => {
      const ids = (a.dataset.affs || "").split(",").map((s) => s.trim());
      a.classList.toggle("is-highlighted", Boolean(affId && ids.includes(affId)));
    });
  };

  affBtns.forEach((btn) => {
    const id = btn.dataset.aff;
    btn.addEventListener("mouseenter", () => setAffHighlight(id));
    btn.addEventListener("mouseleave", () => setAffHighlight(activeAff));
    btn.addEventListener("click", () => {
      activeAff = activeAff === id ? null : id;
      setAffHighlight(activeAff);
    });
  });

  // ------------------------------------------------------------------------
  // 4. Hero Interactive Before/After Slider
  // ------------------------------------------------------------------------
  const slider = document.getElementById("heroSlider");
  const imgBefore = document.getElementById("sliderBefore");
  const imgAfter = document.getElementById("sliderAfter");
  const badgeBefore = document.getElementById("badgeBefore");
  const miniTeacher = document.getElementById("miniTeacher");
  const miniDmd = document.getElementById("miniDmd");
  const miniRise = document.getElementById("miniRise");

  const sceneDomain = document.getElementById("sceneDomain");
  const sceneTitle = document.getElementById("sceneTitle");
  const sceneTargetWrap = document.getElementById("sceneTargetWrap");
  const sceneTarget = document.getElementById("sceneTarget");
  const scenePrompt = document.getElementById("scenePrompt");

  const pickChipsWrap = document.getElementById("pickPresetChips");
  const ocrChipsWrap = document.getElementById("ocrPresetChips");
  const compareModeBtns = Array.from(
    document.querySelectorAll("[data-compare-mode]")
  );

  let currentSceneIdx = 0;
  let compareMode = "dmd"; // "dmd" | "teacher"
  let sliderPct = 50;

  const tileUrl = (slug, role) => `assets/tiles/${slug}_${role}.webp`;

  const setSliderPos = (pct) => {
    sliderPct = Math.max(2, Math.min(98, pct));
    slider.style.setProperty("--pos", `${sliderPct.toFixed(2)}%`);
    slider.setAttribute("aria-valuenow", String(Math.round(sliderPct)));
  };

  const renderScene = (idx) => {
    currentSceneIdx = idx;
    const s = SCENES[idx];

    imgBefore.src = tileUrl(s.slug, compareMode);
    imgBefore.alt = `${s.title[currentLang]} — ${compareMode === "dmd" ? t("slider.dmd") : t("slider.teacher")}`;
    imgAfter.src = tileUrl(s.slug, "rise");
    imgAfter.alt = `${s.title[currentLang]} — ${t("slider.rise")}`;
    badgeBefore.textContent =
      compareMode === "dmd" ? t("slider.dmd") : t("slider.teacher");

    miniTeacher.src = tileUrl(s.slug, "teacher");
    miniTeacher.alt = `${s.title[currentLang]} — ${t("slider.teacher")}`;
    miniDmd.src = tileUrl(s.slug, "dmd");
    miniDmd.alt = `${s.title[currentLang]} — ${t("slider.dmd")}`;
    miniRise.src = tileUrl(s.slug, "rise");
    miniRise.alt = `${s.title[currentLang]} — ${t("slider.rise")}`;

    sceneDomain.textContent = s.domainLabel[currentLang];
    sceneDomain.className = `domain-chip ${s.domain}`;
    sceneTitle.textContent = s.title[currentLang];

    if (s.targetText) {
      sceneTargetWrap.hidden = false;
      sceneTarget.textContent = `"${s.targetText}"`;
    } else {
      sceneTargetWrap.hidden = true;
    }

    scenePrompt.textContent = s.prompt;

    document.querySelectorAll(".preset-chip").forEach((chip) => {
      const i = Number(chip.dataset.idx);
      chip.textContent = SCENES[i].shortLabel[currentLang];
      chip.classList.toggle("is-active", i === idx);
    });

    // Warm adjacent scenes
    const nextIdx = (idx + 1) % SCENES.length;
    ["dmd", "teacher", "rise"].forEach((r) => {
      const pre = new Image();
      pre.src = tileUrl(SCENES[nextIdx].slug, r);
    });
  };

  if (pickChipsWrap && ocrChipsWrap) {
    SCENES.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.dataset.idx = String(idx);
      btn.textContent = s.shortLabel[currentLang];
      btn.addEventListener("click", () => renderScene(idx));
      if (s.domain === "pick") pickChipsWrap.appendChild(btn);
      else ocrChipsWrap.appendChild(btn);
    });
  }

  compareModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      compareMode = btn.dataset.compareMode;
      compareModeBtns.forEach((b) =>
        b.classList.toggle("is-active", b === btn)
      );
      renderScene(currentSceneIdx);
    });
  });

  if (slider) {
    let dragging = false;
    const moveToClientX = (clientX) => {
      const rect = slider.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSliderPos(pct);
    };

    slider.addEventListener("pointerdown", (e) => {
      dragging = true;
      slider.classList.add("is-dragging");
      slider.setPointerCapture(e.pointerId);
      moveToClientX(e.clientX);
    });

    slider.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      moveToClientX(e.clientX);
    });

    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      slider.classList.remove("is-dragging");
      if (slider.hasPointerCapture(e.pointerId)) {
        slider.releasePointerCapture(e.pointerId);
      }
    };
    slider.addEventListener("pointerup", endDrag);
    slider.addEventListener("pointercancel", endDrag);

    slider.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 10 : 3;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSliderPos(sliderPct - step);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSliderPos(sliderPct + step);
      } else if (e.key === "Home") {
        e.preventDefault();
        setSliderPos(2);
      } else if (e.key === "End") {
        e.preventDefault();
        setSliderPos(98);
      }
    });

    setSliderPos(50);
    renderScene(0);
  }

  // ------------------------------------------------------------------------
  // 5. Method Overview Figure Tabs
  // ------------------------------------------------------------------------
  const methodTabs = Array.from(document.querySelectorAll("[data-method-tab]"));
  const methodPanels = Array.from(document.querySelectorAll("[data-method-panel]"));
  const methodZoomBtn = document.getElementById("methodZoomBtn");

  const syncMethodZoomBtn = () => {
    if (!methodZoomBtn) return;
    const hasImage = Boolean(
      document.querySelector(".method-panel.is-active .figure-frame")
    );
    methodZoomBtn.hidden = !hasImage;
  };

  methodTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.methodTab;
      methodTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
      methodPanels.forEach((p) =>
        p.classList.toggle("is-active", p.dataset.methodPanel === target)
      );
      syncMethodZoomBtn();
    });
  });
  syncMethodZoomBtn();

  // ------------------------------------------------------------------------
  // 6. Gallery Filter Tabs (Pick-a-Pic Aesthetics & Black-Box OCR)
  // ------------------------------------------------------------------------
  const galleryTabs = Array.from(document.querySelectorAll("[data-gallery-filter]"));
  const plateCards = Array.from(document.querySelectorAll(".plate-card"));
  const galleryCount = document.getElementById("galleryCount");

  let activeGalleryFilter = "pick";
  const applyGalleryFilter = (filter) => {
    activeGalleryFilter = filter;
    let visible = 0;
    plateCards.forEach((card) => {
      const cats = (card.dataset.category || "").split(" ");
      const show = cats.includes(filter);
      card.hidden = !show;
      if (show) visible += 1;
    });
    galleryTabs.forEach((b) =>
      b.classList.toggle("is-active", b.dataset.galleryFilter === filter)
    );
    if (galleryCount) {
      galleryCount.textContent = I18N[currentLang].galleryCount(visible);
    }
  };

  galleryTabs.forEach((btn) => {
    btn.addEventListener("click", () => applyGalleryFilter(btn.dataset.galleryFilter));
  });
  applyGalleryFilter("pick");

  // ------------------------------------------------------------------------
  // 7. Quantitative Results Tabs
  // ------------------------------------------------------------------------
  const resultTabs = Array.from(document.querySelectorAll("[data-result-tab]"));
  const resultPanels = Array.from(document.querySelectorAll("[data-result-panel]"));

  resultTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.resultTab;
      resultTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
      resultPanels.forEach((p) =>
        p.classList.toggle("is-active", p.dataset.resultPanel === target)
      );
    });
  });

  // ------------------------------------------------------------------------
  // 8. Fullscreen Lightbox with Arrow Navigation & Escape
  // ------------------------------------------------------------------------
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const lightboxCounter = document.getElementById("lightboxCounter");
  const lightboxClose = document.getElementById("lightboxClose");
  const lightboxPrev = document.getElementById("lightboxPrev");
  const lightboxNext = document.getElementById("lightboxNext");

  let lbItems = [];
  let lbIndex = 0;

  const renderLightbox = () => {
    if (!lbItems.length) return;
    const item = lbItems[lbIndex];
    lightboxImg.src = item.src;
    lightboxImg.alt = item.caption || "Full-resolution figure";
    lightboxCaption.textContent = item.caption || "";
    lightboxCounter.textContent = `${lbIndex + 1} / ${lbItems.length}`;
    const multi = lbItems.length > 1;
    lightboxPrev.hidden = !multi;
    lightboxNext.hidden = !multi;
    lightboxCounter.hidden = !multi;
  };

  const openLightbox = (items, startIdx = 0) => {
    lbItems = items;
    lbIndex = startIdx;
    renderLightbox();
    lightbox.classList.add("is-open");
    document.body.style.overflow = "hidden";
    lightboxClose.focus();
  };

  const closeLightbox = () => {
    lightbox.classList.remove("is-open");
    document.body.style.overflow = "";
    lightboxImg.src = "";
  };

  const stepLightbox = (delta) => {
    if (lbItems.length < 2) return;
    lbIndex = (lbIndex + delta + lbItems.length) % lbItems.length;
    renderLightbox();
  };

  // Wire all [data-lightbox] elements grouped by data-lb-group
  const lbTriggers = Array.from(document.querySelectorAll("[data-lightbox]"));
  lbTriggers.forEach((el) => {
    el.addEventListener("click", () => {
      const group = el.dataset.lbGroup;
      if (group) {
        const siblings = lbTriggers.filter((x) => {
          if (x.dataset.lbGroup !== group) return false;
          const card = x.closest(".plate-card");
          return !card || !card.hidden;
        });
        const items = siblings.map((x) => {
          const img = x.querySelector("img") || x;
          return {
            src: x.dataset.lbSrc || img.currentSrc || img.src,
            caption: x.dataset.lbCaption || img.alt || "",
          };
        });
        const idx = Math.max(0, siblings.indexOf(el));
        openLightbox(items, idx);
      } else {
        const img = el.querySelector("img") || el;
        openLightbox(
          [
            {
              src: el.dataset.lbSrc || img.currentSrc || img.src,
              caption: el.dataset.lbCaption || img.alt || "",
            },
          ],
          0
        );
      }
    });
  });

  // Mini cards under hero slider
  [
    { el: miniTeacher, roleKey: "slider.teacher" },
    { el: miniDmd, roleKey: "slider.dmd" },
    { el: miniRise, roleKey: "slider.rise" },
  ].forEach((entry, idx, arr) => {
    const btn = entry.el?.closest("button");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const s = SCENES[currentSceneIdx];
      openLightbox(
        arr.map((a) => ({
          src: a.el.src,
          caption: `${s.title[currentLang]} — ${t(a.roleKey)} | ${s.prompt}`,
        })),
        idx
      );
    });
  });

  // Method zoom button
  if (methodZoomBtn) {
    methodZoomBtn.addEventListener("click", () => {
      const activeFrame = document.querySelector(
        ".method-panel.is-active .figure-frame"
      );
      if (activeFrame) activeFrame.click();
    });
  }

  lightboxClose?.addEventListener("click", closeLightbox);
  lightboxPrev?.addEventListener("click", () => stepLightbox(-1));
  lightboxNext?.addEventListener("click", () => stepLightbox(1));
  lightbox?.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });

  window.addEventListener("keydown", (e) => {
    if (!lightbox.classList.contains("is-open")) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") stepLightbox(-1);
    else if (e.key === "ArrowRight") stepLightbox(1);
  });

  // ------------------------------------------------------------------------
  // 9. One-click Copy buttons (Quickstart & BibTeX)
  // ------------------------------------------------------------------------
  const COPY_ICON = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
  const CHECK_ICON = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`;

  const syncCopyBtnLabels = () => {
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      if (btn.classList.contains("is-copied")) return;
      const key = btn.dataset.copyLabel || "copy";
      btn.innerHTML = `${COPY_ICON} ${t(key)}`;
    });
  };

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const el = document.getElementById(btn.dataset.copyTarget);
      if (!el) return;
      const text = el.textContent || "";
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      btn.classList.add("is-copied");
      btn.innerHTML = `${CHECK_ICON} ${t("copied")}`;
      setTimeout(() => {
        btn.classList.remove("is-copied");
        const key = btn.dataset.copyLabel || "copy";
        btn.innerHTML = `${COPY_ICON} ${t(key)}`;
      }, 1800);
    });
  });

  // ------------------------------------------------------------------------
  // 10. Language Toggle (EN / 中文)
  // ------------------------------------------------------------------------
  const langBtns = Array.from(document.querySelectorAll("[data-lang-btn]"));
  const applyLang = (lang) => {
    currentLang = lang === "zh" ? "zh" : "en";
    try {
      localStorage.setItem("rise_lang", currentLang);
    } catch {}
    document.documentElement.lang = currentLang === "zh" ? "zh-CN" : "en";
    document.title = t("pageTitle");

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const val = I18N[currentLang][el.dataset.i18n];
      if (val !== undefined) el.textContent = val;
    });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const val = I18N[currentLang][el.dataset.i18nHtml];
      if (val !== undefined) el.innerHTML = val;
    });

    langBtns.forEach((b) =>
      b.classList.toggle("is-active", b.dataset.langBtn === currentLang)
    );

    if (slider) renderScene(currentSceneIdx);
    applyGalleryFilter(activeGalleryFilter);
    syncCopyBtnLabels();
  };

  langBtns.forEach((btn) => {
    btn.addEventListener("click", () => applyLang(btn.dataset.langBtn));
  });

  applyLang(currentLang);
})();
