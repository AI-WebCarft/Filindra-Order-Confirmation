/* ====================================================================== I18N */
export const I18n = (() => {
  const fr = {
    title: "Assistante vocale", call: "Appel", transcript: "Transcription",
    "card.title": "Demande en cours", "card.empty": "Les informations apparaîtront ici pendant l'appel.", "card.done": "Action exécutée",
    "f.request": "Demande", "f.order": "Commande", "f.status": "Statut", "f.delivery": "Livraison", "f.client": "Client",
    "v.cancel": "Annulation", "v.pending": "En attente", "v.cancelled": "Annulée", "v.evening": "Soirée", "v.headphones": "Casque audio", "v.order": "n° {id}",
    "v.empty": "vide", toConfirm: "à confirmer",
    "id.none": "Identité non vérifiée", "id.pending": "Vérification de l'identité…", "id.verified": "Identité vérifiée",
    "s.listening": "En écoute…", "s.thinking": "Réflexion…", "s.speaking": "Parle…", "s.interrupted": "Interrompue", "s.hint": "touchez l'orbe pour interrompre",
    begin: "Démarrer l'appel", preparing: "Chargement…", consent: "Cet appel peut être enregistré.", "privacy.link": "Confidentialité",
    live: "En direct · {t}", hang: "Terminer l'appel", again: "Nouvel appel", interrupt: "Interrompre l'assistante",
    "mic.on": "Activer le micro", "mic.mute": "Couper le micro", "mic.wait": "Ouverture du micro…", "keys.open": "Répondre au clavier", "keys.label": "Votre réponse", "keys.hint": "Écrivez votre réponse…", "keys.send": "Envoyer",
    "e.mic": "Micro non autorisé. L'appel continue en démonstration ; vous pouvez aussi écrire.", "e.mic.act": "Écrire",
    "e.connection": "Connexion perdue. L'appel est en pause.", "e.connection.act": "Réessayer", "e.retrying": "Reconnexion…",
    "sum.cancelled": "Commande annulée", "sum.kept": "Commande conservée", "sum.text": "Durée {t} · Casque audio, 79,00 €", copy: "Copier la transcription", copied: "Copié", copyFail: "Copie impossible",
    model: "Modèle", loading: "Chargement…", ready: "Prêt", "m.scratch": "Notre propre modèle, entraîné de zéro", "m.pretrained": "Un modèle existant, prêt à l'emploi",
    "theme.dark": "Passer en mode sombre", "theme.light": "Passer en mode clair", "sound.on": "Activer les sons", "sound.off": "Couper les sons", lang: "Langue",
    client: "CLIENT", agent: "ASSISTANTE", cut: "interrompue",
    "privacy.title": "Confidentialité", "privacy.demo": "Ceci est une démonstration : la cliente, la commande et la conversation sont fictives. Rien n'est enregistré ni envoyé. Si vous activez le micro, seul son volume est lu, sur cet appareil, pour animer l'orbe.",
    "privacy.mask": "Après la vérification d'identité, le numéro de commande et le code postal sont partiellement masqués.",
    "privacy.law": "Un service réel devra respecter le RGPD et la loi marocaine 09-08 : information préalable, finalité définie, durée de conservation limitée, droits d'accès, de rectification et d'opposition.", "privacy.close": "Compris",
  };
  const en = {
    title: "Voice assistant", call: "Call", transcript: "Transcript",
    "card.title": "Current request", "card.empty": "Details will appear here during the call.", "card.done": "Action completed",
    "f.request": "Request", "f.order": "Order", "f.status": "Status", "f.delivery": "Delivery", "f.client": "Customer",
    "v.cancel": "Cancellation", "v.pending": "Pending", "v.cancelled": "Cancelled", "v.evening": "Evening", "v.headphones": "Headphones", "v.order": "no. {id}",
    "v.empty": "empty", toConfirm: "to confirm",
    "id.none": "Identity not verified", "id.pending": "Checking identity…", "id.verified": "Identity verified",
    "s.listening": "Listening…", "s.thinking": "Thinking…", "s.speaking": "Speaking…", "s.interrupted": "Interrupted", "s.hint": "tap the orb to interrupt",
    begin: "Start the call", preparing: "Loading…", consent: "This call may be recorded.", "privacy.link": "Privacy",
    live: "Live · {t}", hang: "End the call", again: "New call", interrupt: "Interrupt the assistant",
    "mic.on": "Turn on the microphone", "mic.mute": "Mute the microphone", "mic.wait": "Opening the microphone…", "keys.open": "Reply with the keyboard", "keys.label": "Your reply", "keys.hint": "Type your reply…", "keys.send": "Send",
    "e.mic": "Microphone not allowed. The call continues as a demo; you can also type.", "e.mic.act": "Type",
    "e.connection": "Connection lost. The call is paused.", "e.connection.act": "Retry", "e.retrying": "Reconnecting…",
    "sum.cancelled": "Order cancelled", "sum.kept": "Order kept", "sum.text": "Duration {t} · Headphones, €79.00", copy: "Copy transcript", copied: "Copied", copyFail: "Could not copy",
    model: "Model", loading: "Loading…", ready: "Ready", "m.scratch": "Our own model, trained from zero", "m.pretrained": "An existing model, ready to use",
    "theme.dark": "Switch to dark mode", "theme.light": "Switch to light mode", "sound.on": "Turn sounds on", "sound.off": "Turn sounds off", lang: "Language",
    client: "CUSTOMER", agent: "ASSISTANT", cut: "interrupted",
    "privacy.title": "Privacy", "privacy.demo": "This is a demo: the customer, the order and the conversation are fictional. Nothing is recorded or sent. If you turn on the microphone, only its volume is read, on this device, to animate the orb.",
    "privacy.mask": "Once identity is verified, the order number and postal code are partly masked.",
    "privacy.law": "A real service must comply with the GDPR and Moroccan law 09-08: prior notice, a defined purpose, limited retention, and the rights of access, correction and objection.", "privacy.close": "Got it",
  };
  const ar = {
    title: "مساعدة صوتية", call: "المكالمة", transcript: "نص المكالمة",
    "card.title": "الطلب الحالي", "card.empty": "ستظهر المعلومات هنا أثناء المكالمة.", "card.done": "تم تنفيذ الإجراء",
    "f.request": "الطلب", "f.order": "الطلبية", "f.status": "الحالة", "f.delivery": "التوصيل", "f.client": "الزبون",
    "v.cancel": "إلغاء", "v.pending": "قيد الانتظار", "v.cancelled": "ملغاة", "v.evening": "مساءً", "v.headphones": "سماعات رأس", "v.order": "رقم {id}",
    "v.empty": "فارغ", toConfirm: "للتأكيد",
    "id.none": "الهوية غير مؤكدة", "id.pending": "جارٍ التحقق من الهوية…", "id.verified": "تم التحقق من الهوية",
    "s.listening": "أستمع…", "s.thinking": "أفكر…", "s.speaking": "أتحدث…", "s.interrupted": "تمت المقاطعة", "s.hint": "المس الكرة للمقاطعة",
    begin: "ابدأ المكالمة", preparing: "جارٍ التحميل…", consent: "قد يتم تسجيل هذه المكالمة.", "privacy.link": "الخصوصية",
    live: "مباشر · {t}", hang: "إنهاء المكالمة", again: "مكالمة جديدة", interrupt: "مقاطعة المساعدة",
    "mic.on": "تشغيل الميكروفون", "mic.mute": "كتم الميكروفون", "mic.wait": "جارٍ فتح الميكروفون…", "keys.open": "الرد بلوحة المفاتيح", "keys.label": "ردك", "keys.hint": "اكتب ردك…", "keys.send": "إرسال",
    "e.mic": "لم يُسمح بالميكروفون. تستمر المكالمة كعرض تجريبي، ويمكنك الكتابة أيضًا.", "e.mic.act": "اكتب",
    "e.connection": "انقطع الاتصال. المكالمة متوقفة مؤقتًا.", "e.connection.act": "أعد المحاولة", "e.retrying": "جارٍ إعادة الاتصال…",
    "sum.cancelled": "تم إلغاء الطلبية", "sum.kept": "تم الاحتفاظ بالطلبية", "sum.text": "المدة {t} · سماعات رأس، \u206679,00 €\u2069", copy: "نسخ النص", copied: "تم النسخ", copyFail: "تعذر النسخ",
    model: "النموذج", loading: "جارٍ التحميل…", ready: "جاهز", "m.scratch": "نموذجنا الخاص، دُرّب من الصفر", "m.pretrained": "نموذج موجود وجاهز للاستعمال",
    "theme.dark": "الوضع الداكن", "theme.light": "الوضع الفاتح", "sound.on": "تشغيل الأصوات", "sound.off": "كتم الأصوات", lang: "اللغة",
    client: "الزبون", agent: "المساعدة", cut: "تمت المقاطعة",
    "privacy.title": "الخصوصية", "privacy.demo": "هذا عرض تجريبي: الزبونة والطلبية والمحادثة خيالية. لا يتم تسجيل أو إرسال أي شيء. إذا شغّلت الميكروفون، يُقرأ مستوى الصوت فقط، على هذا الجهاز، لتحريك الكرة.",
    "privacy.mask": "بعد التحقق من الهوية، يُخفى جزء من رقم الطلبية والرمز البريدي.",
    "privacy.law": "يجب على أي خدمة حقيقية احترام اللائحة الأوروبية لحماية البيانات والقانون المغربي 09-08: إعلام مسبق، وغرض محدد، ومدة حفظ محدودة، وحق الولوج والتصحيح والتعرض.", "privacy.close": "فهمت",
  };
  // code → [nom affiché, sigle, attribut lang, dictionnaire]
  const LANGS = { fr: ["Français", "FR", "fr", fr], ar: ["العربية", "ع", "ar", ar], ary: ["الدارجة", "دا", "ar-MA", ar], en: ["English", "EN", "en", en] };
  let current = "fr";
  const t = (key, vars = {}, lang = current) => (LANGS[lang][3][key] ?? fr[key] ?? key).replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");
  return { LANGS, t, get lang() { return current; }, set lang(l) { if (LANGS[l]) current = l; }, tag: (l = current) => LANGS[l][2], dir: (l = current) => (LANGS[l][3] === ar ? "rtl" : "ltr") };
})();
export const t = I18n.t;
