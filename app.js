/* Smart AI Weed Detector
 * Runs YOLOv8n (Crop/Weed) in the browser with onnxruntime-web.
 * Model: Skriller0208/Crop-Weed-Classifier (AGPL-3.0)
 */
(() => {
  'use strict';

  // -------------------- Config --------------------
  const MODEL_URL = 'model/best.onnx';
  const MODEL_META_URL = 'model/model.json';
  const DEFAULT_INPUT_SIZE = 640;
  const DEFAULT_CLASSES = ['Crop', 'Weed'];
  const STORAGE_KEYS = {
    lang: 'sawd_lang',
    history: 'sawd_history',
    map: 'sawd_map',
    conf: 'sawd_conf'
  };

  // -------------------- i18n --------------------
  const I18N = {
    en: {
      appName: 'Smart AI Weed Detector',
      tagline: 'For Chamarajanagar & Mysore farmers',
      safetyBanner: 'This tool helps you spot weeds in a photo. It can make mistakes. <strong>Always check your field yourself before taking any action.</strong> No herbicide or chemical advice is given.',
      step1: 'Step 1',
      detectorTitle: 'Scan a plant photo',
      detectorSub: 'Take a clear photo close to the plant. Good light gives better results.',
      modelLoading: 'Loading AI model…',
      modelReady: 'AI model ready',
      modelError: 'Model not loaded',
      placeholderTitle: 'A photo will appear here',
      placeholderSub: 'Use the camera or upload a photo from your gallery',
      analyzing: 'Analyzing photo…',
      openCamera: 'Open camera',
      capture: 'Capture photo',
      stopCamera: 'Stop camera',
      uploadPhoto: 'Upload photo',
      cameraHelp: 'Camera needs HTTPS and your permission. If it doesn\'t open, use "Upload photo".',
      weedsFound: 'Weeds found',
      cropsFound: 'Crops found',
      avgConfidence: 'Avg. confidence',
      verdictIdle: 'Upload or capture a photo to start.',
      verdictClear: 'No weeds detected. Still check the field yourself — the model can miss small weeds.',
      verdictWeeds: '{n} weed(s) detected. Check these areas in your field before taking action.',
      verdictUnsure: 'Not sure. The photo may be unclear, too far, or different from the model\'s training. Please retake a closer, well-lit photo.',
      verdictError: 'Could not analyze this photo. Please try another photo.',
      confLabel: 'Confidence threshold',
      confHint: 'Lower shows more detections (may include mistakes). Higher shows only confident ones.',
      detectionsTitle: 'Detections',
      noDetectionsYet: 'No detections yet.',
      noDetections: 'No plants detected above the confidence threshold.',
      saveResult: 'Save to history',
      retake: 'Clear / retake',
      step2: 'Step 2',
      mapTitle: 'Field map',
      mapSub: 'Mark each section of your field. Tap a section, then scan a photo for it. Colours show weed level.',
      rows: 'Rows',
      cols: 'Cols',
      legendNone: 'Not scanned',
      legendClear: 'No weeds',
      legendLow: '1-2 weeds',
      legendMed: '3-5 weeds',
      legendHigh: '6+ weeds',
      selectedSection: 'Selected section:',
      applyToSection: 'Apply current result to section',
      clearMap: 'Clear map',
      mapNote: 'Map is saved on this device.',
      step3: 'Step 3',
      historyTitle: 'Scan history',
      historySub: 'Saved on this device only. Useful to track a field over time.',
      clearHistory: 'Clear history',
      noHistory: 'No saved scans yet.',
      aboutTitle: 'How it works & limits',
      aboutHowTitle: 'On your device',
      aboutHowBody: 'The photo is analyzed in your browser using an AI model (YOLOv8n). Your photo is not uploaded to a server by this app.',
      aboutLimitsTitle: 'Limitations',
      aboutLimitsBody: 'The model was trained on a small dataset (about 400 images). It may miss weeds or confuse crops and weeds, especially in different crops, growth stages, light, or camera angles. A "not sure" result means you should retake a closer, clearer photo.',
      aboutSafetyTitle: 'Safety',
      aboutSafetyBody: 'Results are for guidance only. Always confirm in the field. This app does not recommend herbicides or chemicals. For treatment decisions, consult your local agriculture officer / KVK.',
      footerModel: 'Model:',
      footerCredit: 'Built for farmers in Chamarajanagar & Mysore. Runs on-device — no paid API.',
      weed: 'Weed',
      crop: 'Crop',
      section: 'Section',
      notScanned: 'Not scanned',
      weedsLabel: 'weeds',
      cropsLabel: 'crops',
      saved: 'Saved',
      justNow: 'Just now',
      camNotSupported: 'Camera is not supported in this browser. Please use "Upload photo".',
      camPermission: 'Camera permission was denied. You can allow camera in your browser settings, or use "Upload photo".',
      camNotFound: 'No camera found on this device. Please use "Upload photo".',
      camHttps: 'Camera needs a secure connection (HTTPS). Open the GitHub Pages link, or use "Upload photo".',
      camError: 'Could not open the camera. Please use "Upload photo".',
      modelLoadError: 'Could not load the AI model. Check your connection and reload the page. If you run this locally, use a local web server (see README).',
      invalidImage: 'Could not read this image. Please try another photo.',
      loadImageFirst: 'Please capture or upload a photo first.',
      nothingToSave: 'Run a detection first, then save.'
    },
    kn: {
      appName: 'ಸ್ಮಾರ್ಟ್ AI ಕಳೆ ಪತ್ತೆ',
      tagline: 'ಚಾಮರಾಜನಗರ ಮತ್ತು ಮೈಸೂರು ರೈತರಿಗಾಗಿ',
      safetyBanner: 'ಈ ಸಾಧನವು ಫೋಟೋದಲ್ಲಿ ಕಳೆಗಳನ್ನು ಗುರುತಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ. ಇದು ತಪ್ಪು ಮಾಡಬಹುದು. <strong>ಯಾವುದೇ ಕ್ರಮ ತೆಗೆದುಕೊಳ್ಳುವ ಮೊದಲು ನಿಮ್ಮ ಹೊಲವನ್ನು ನೀವೇ ಪರಿಶೀಲಿಸಿ.</strong> ಯಾವುದೇ ಗೊಬ್ಬರ/ರಾಸಾಯನಿಕ ಸಲಹೆ ನೀಡಲಾಗುವುದಿಲ್ಲ.',
      step1: 'ಹಂತ 1',
      detectorTitle: 'ಸಸ್ಯದ ಫೋಟೋ ಪರಿಶೀಲಿಸಿ',
      detectorSub: 'ಸಸ್ಯದ ಹತ್ತಿರ ಸ್ಪಷ್ಟ ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ. ಒಳ್ಳೆಯ ಬೆಳಕು ಉತ್ತಮ ಫಲಿತಾಂಶ ನೀಡುತ್ತದೆ.',
      modelLoading: 'AI ಮಾದರಿ ಲೋಡ್ ಆಗುತ್ತಿದೆ…',
      modelReady: 'AI ಮಾದರಿ ಸಿದ್ಧವಾಗಿದೆ',
      modelError: 'ಮಾದರಿ ಲೋಡ್ ಆಗಲಿಲ್ಲ',
      placeholderTitle: 'ಫೋಟೋ ಇಲ್ಲಿ ಕಾಣಿಸುತ್ತದೆ',
      placeholderSub: 'ಕ್ಯಾಮೆರಾ ಬಳಸಿ ಅಥವಾ ಗ್ಯಾಲರಿಯಿಂದ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ',
      analyzing: 'ಫೋಟೋ ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ…',
      openCamera: 'ಕ್ಯಾಮೆರಾ ತೆರೆಯಿರಿ',
      capture: 'ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ',
      stopCamera: 'ಕ್ಯಾಮೆರಾ ನಿಲ್ಲಿಸಿ',
      uploadPhoto: 'ಫೋಟೋ ಅಪ್‌ಲೋಡ್',
      cameraHelp: 'ಕ್ಯಾಮೆರಾಗೆ HTTPS ಮತ್ತು ನಿಮ್ಮ ಅನುಮತಿ ಬೇಕು. ತೆರೆಯದಿದ್ದರೆ, "ಫೋಟೋ ಅಪ್‌ಲೋಡ್" ಬಳಸಿ.',
      weedsFound: 'ಕಂಡುಬಂದ ಕಳೆಗಳು',
      cropsFound: 'ಕಂಡುಬಂದ ಬೆಳೆಗಳು',
      avgConfidence: 'ಸರಾಸರಿ ನಂಬಿಕೆ',
      verdictIdle: 'ಪ್ರಾರಂಭಿಸಲು ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ತೆಗೆದುಕೊಳ್ಳಿ.',
      verdictClear: 'ಕಳೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ. ಆದರೂ ಹೊಲವನ್ನು ನೀವೇ ಪರಿಶೀಲಿಸಿ — ಮಾದರಿ ಸಣ್ಣ ಕಳೆಗಳನ್ನು ಬಿಡಬಹುದು.',
      verdictWeeds: '{n} ಕಳೆ(ಗಳು) ಕಂಡುಬಂದಿವೆ. ಯಾವುದೇ ಕ್ರಮ ತೆಗೆದುಕೊಳ್ಳುವ ಮೊದಲು ಹೊಲದಲ್ಲಿ ಈ ಸ್ಥಳಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.',
      verdictUnsure: 'ಖಚಿತವಿಲ್ಲ. ಫೋಟೋ अस्पಷ್ಟವಾಗಿರಬಹುದು, ದೂರದಿಂದ ಇರಬಹುದು, ಅಥವಾ ಮಾದರಿ ಕಲಿತ ಚಿತ್ರಗಳಿಗೆ ಭಿನ್ನವಾಗಿರಬಹುದು. ದಯವಿಟ್ಟು ಹತ್ತಿರದಿಂದ, ಸ್ಪಷ್ಟ ಬೆಳಕಿನಲ್ಲಿ ಮತ್ತೆ ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ.',
      verdictError: 'ಈ ಫೋಟೋವನ್ನು ಪರಿಶೀಲಿಸಲಾಗಲಿಲ್ಲ. ಬೇರೆ ಫೋಟೋ ಪ್ರಯತ್ನಿಸಿ.',
      confLabel: 'ನಂಬಿಕೆ ಮಿತಿ',
      confHint: 'ಕಡಿಮೆ ಮಿತಿ ಹೆಚ್ಚು ಗುರುತುಗಳನ್ನು ತೋರಿಸುತ್ತದೆ (ತಪ್ಪುಗಳೂ ಇರಬಹುದು). ಹೆಚ್ಚು ಮಿತಿ ಕೇವಲ ಖಚಿತವಾದವುಗಳನ್ನು ತೋರಿಸುತ್ತದೆ.',
      detectionsTitle: 'ಗುರುತುಗಳು',
      noDetectionsYet: 'ಇನ್ನೂ ಯಾವುದೇ ಗುರುತುಗಳಿಲ್ಲ.',
      noDetections: 'ನಂಬಿಕೆ ಮಿತಿಗಿಂತ ಮೇಲೆ ಯಾವುದೇ ಸಸ್ಯಗಳು ಕಂಡುಬಂದಿಲ್ಲ.',
      saveResult: 'ಇತಿಹಾಸದಲ್ಲಿ ಉಳಿಸಿ',
      retake: 'ಅಳಿಸಿ / ಮತ್ತೆ ತೆಗೆದುಕೊಳ್ಳಿ',
      step2: 'ಹಂತ 2',
      mapTitle: 'ಹೊಲ ನಕ್ಷೆ',
      mapSub: 'ನಿಮ್ಮ ಹೊಲದ ಪ್ರತಿಯೊಂದು ಭಾಗವನ್ನು ಗುರುತಿಸಿ. ಒಂದು ಭಾಗವನ್ನು ಟ್ಯಾಪ್ ಮಾಡಿ, ನಂತರ ಅದರ ಫೋಟೋ ಪರಿಶೀಲಿಸಿ. ಬಣ್ಣಗಳು ಕಳೆ ಮಟ್ಟವನ್ನು ತೋರಿಸುತ್ತವೆ.',
      rows: 'ಸಾಲುಗಳು',
      cols: 'ಕಾಲಂಗಳು',
      legendNone: 'ಪರಿಶೀಲಿಸಲಾಗಿಲ್ಲ',
      legendClear: 'ಕಳೆ ಇಲ್ಲ',
      legendLow: '1-2 ಕಳೆ',
      legendMed: '3-5 ಕಳೆ',
      legendHigh: '6+ ಕಳೆ',
      selectedSection: 'ಆಯ್ಕೆ ಮಾಡಿದ ಭಾಗ:',
      applyToSection: 'ಈ ಫಲಿತಾಂಶವನ್ನು ಭಾಗಕ್ಕೆ ಅನ್ವಯಿಸಿ',
      clearMap: 'ನಕ್ಷೆ ಅಳಿಸಿ',
      mapNote: 'ನಕ್ಷೆ ಈ ಸಾಧನದಲ್ಲೇ ಉಳಿಯುತ್ತದೆ.',
      step3: 'ಹಂತ 3',
      historyTitle: 'ಪರಿಶೀಲನೆ ಇತಿಹಾಸ',
      historySub: 'ಈ ಸಾಧನದಲ್ಲಿ ಮಾತ್ರ ಉಳಿಯುತ್ತದೆ. ಹೊಲವನ್ನು ಕಾಲಾನಂತರದಲ್ಲಿ ಗಮನಿಸಲು ಉಪಯುಕ್ತ.',
      clearHistory: 'ಇತಿಹಾಸ ಅಳಿಸಿ',
      noHistory: 'ಇನ್ನೂ ಉಳಿಸಿದ ಪರಿಶೀಲನೆಗಳಿಲ್ಲ.',
      aboutTitle: 'ಇದು ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ ಮತ್ತು ಮಿತಿಗಳು',
      aboutHowTitle: 'ನಿಮ್ಮ ಸಾಧನದಲ್ಲೇ',
      aboutHowBody: 'ಫೋಟೋವನ್ನು ನಿಮ್ಮ ಬ್ರೌಸರ್‌ನಲ್ಲೇ AI ಮಾದರಿ (YOLOv8n) ಬಳಸಿ ಪರಿಶೀಲಿಸಲಾಗುತ್ತದೆ. ಈ ಅಪ್ಲಿಕೇಶನ್ ನಿಮ್ಮ ಫೋಟೋವನ್ನು ಸರ್ವರ್‌ಗೆ ಅಪ್‌ಲೋಡ್ ಮಾಡುವುದಿಲ್ಲ.',
      aboutLimitsTitle: 'ಮಿತಿಗಳು',
      aboutLimitsBody: 'ಈ ಮಾದರಿಯನ್ನು ಸಣ್ಣ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ (ಸುಮಾರು 400 ಚಿತ್ರಗಳು) ತರಬೇತಿ ಮಾಡಲಾಗಿದೆ. ವಿಭಿನ್ನ ಬೆಳೆಗಳು, ಬೆಳವಣಿಗೆ ಹಂತಗಳು, ಬೆಳಕು ಅಥವಾ ಕ್ಯಾಮೆರಾ ಕೋನಗಳಲ್ಲಿ ಇದು ಕಳೆಗಳನ್ನು ತಪ್ಪಿಸಬಹುದು ಅಥವಾ ಬೆಳೆ/ಕಳೆಗಳನ್ನು ಗೊಂದಲಗೊಳಿಸಬಹುದು. "ಖಚಿತವಿಲ್ಲ" ಎಂದರೆ ಹತ್ತಿರದಿಂದ ಸ್ಪಷ್ಟ ಫೋಟೋ ಮತ್ತೆ ತೆಗೆದುಕೊಳ್ಳಿ.',
      aboutSafetyTitle: 'ಸುರಕ್ಷತೆ',
      aboutSafetyBody: 'ಫಲಿತಾಂಶಗಳು ಮಾರ್ಗದರ್ಶನಕ್ಕೆ ಮಾತ್ರ. ಯಾವಾಗಲೂ ಹೊಲದಲ್ಲಿ ಖಚಿತಪಡಿಸಿ. ಈ ಅಪ್ಲಿಕೇಶನ್ ಗೊಬ್ಬರಗಳು ಅಥವಾ ರಾಸಾಯನಿಕಗಳನ್ನು ಶಿಫಾರಸು ಮಾಡುವುದಿಲ್ಲ. ಚಿಕಿತ್ಸೆಯ ನಿರ್ಧಾರಗಳಿಗೆ ನಿಮ್ಮ ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿ / KVK ಅನ್ನು ಸಂಪರ್ಕಿಸಿ.',
      footerModel: 'ಮಾದರಿ:',
            footerCredit: '????????? ????? ?????? ????????? ?????????????. ????????????? ??????????????????? ? ????? API ????.',
      aboutEyebrow: '?????? ?????',
      aboutLead: '???????? AI ??? ????? ?????? ?????? ??????? ???? ???? ???? ???? ????????? ??? ????????? ???? ????? ??? ???? ??????????.',
      contactEyebrow: '??????',
      contactTitle: '?????????',
      contactSub: '???????????, ?????????? ???? ???????, ???? ?????? ????????? ? ?????????? ????????? ????????? ?????????.',
      contactProjectTitle: '?????',
      contactProjectArea: '????????? ????? ??????, ???????',
      contactGithubTitle: 'GitHub',
      contactGithubSub: '???????????? ???? ???? ???? ????????????? ??????.',
      contactNoteTitle: '?????????',
      contactNoteBody: '???? ????????? ????????????, ???????? ????????????? ???????? ????????? ????? ????? ?????? ???? ??????? ???? KVK ????? ?????????.',
      weed: 'ಕಳೆ',
      crop: 'ಬೆಳೆ',
      section: 'ಭಾಗ',
      notScanned: 'ಪರಿಶೀಲಿಸಲಾಗಿಲ್ಲ',
      weedsLabel: 'ಕಳೆಗಳು',
      cropsLabel: 'ಬೆಳೆಗಳು',
      saved: 'ಉಳಿಸಲಾಗಿದೆ',
      justNow: 'ಈಗಲೇ',
      camNotSupported: 'ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಕ್ಯಾಮೆರಾ ಬೆಂಬಲಿತವಲ್ಲ. ದಯವಿಟ್ಟು "ಫೋಟೋ ಅಪ್‌ಲೋಡ್" ಬಳಸಿ.',
      camPermission: 'ಕ್ಯಾಮೆರಾ ಅನುಮತಿ ನಿರಾಕರಿಸಲಾಗಿದೆ. ಬ್ರೌಸರ್ ಸೆಟ್ಟಿಂಗ್‌ಗಳಲ್ಲಿ ಅನುಮತಿ ನೀಡಿ, ಅಥವಾ "ಫೋಟೋ ಅಪ್‌ಲೋಡ್" ಬಳಸಿ.',
      camNotFound: 'ಈ ಸಾಧನದಲ್ಲಿ ಕ್ಯಾಮೆರಾ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು "ಫೋಟೋ ಅಪ್‌ಲೋಡ್" ಬಳಸಿ.',
      camHttps: 'ಕ್ಯಾಮೆರಾಗೆ ಸುರಕ್ಷಿತ ಸಂಪರ್ಕ (HTTPS) ಬೇಕು. GitHub Pages ಲಿಂಕ್ ತೆರೆಯಿರಿ, ಅಥವಾ "ಫೋಟೋ ಅಪ್‌ಲೋಡ್" ಬಳಸಿ.',
      camError: 'ಕ್ಯಾಮೆರಾ ತೆರೆಯಲಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು "ಫೋಟೋ ಅಪ್‌ಲೋಡ್" ಬಳಸಿ.',
      modelLoadError: 'AI ಮಾದರಿ ಲೋಡ್ ಆಗಲಿಲ್ಲ. ಸಂಪರ್ಕ ಪರಿಶೀಲಿಸಿ ಮತ್ತು ಪುಟವನ್ನು ಮರುಲೋಡ್ ಮಾಡಿ. ಸ್ಥಳೀಯವಾಗಿ ಚಾಲನೆ ಮಾಡುತ್ತಿದ್ದರೆ, ಸ್ಥಳೀಯ ವೆಬ್ ಸರ್ವರ್ ಬಳಸಿ (README ನೋಡಿ).',
      invalidImage: 'ಈ ಚಿತ್ರವನ್ನು ಓದಲಾಗಲಿಲ್ಲ. ಬೇರೆ ಫೋಟೋ ಪ್ರಯತ್ನಿಸಿ.',
      loadImageFirst: 'ದಯವಿಟ್ಟು ಮೊದಲು ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ ಅಥವಾ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.',
      nothingToSave: 'ಮೊದಲು ಪರಿಶೀಲಿಸಿ, ನಂತರ ಉಳಿಸಿ.'
    }
  };
  // -------------------- State --------------------
  const state = {
    lang: localStorage.getItem(STORAGE_KEYS.lang) || 'en',
    session: null,
    modelMeta: { inputSize: DEFAULT_INPUT_SIZE, classes: DEFAULT_CLASSES.slice() },
    confThreshold: Number(localStorage.getItem(STORAGE_KEYS.conf) || 0.35),
    currentImage: null,      // {src, name, width, height, element}
    currentDetections: [],   // filtered detections for display
    rawOutput: null,         // cached model output for re-thresholding
    lastInference: null,     // {detections, weedCount, cropCount, avgConf, imageSrc}
    stream: null,
    map: loadMap(),
    history: loadHistory(),
    selectedSection: 1
  };

  // -------------------- DOM --------------------
  const $ = (id) => document.getElementById(id);
  const video = $('video');
  const photo = $('photo');
  const overlay = $('overlay');
  const viewport = $('viewport');
  const placeholder = $('placeholder');
  const loadingOverlay = $('loadingOverlay');
  const loadingText = $('loadingText');
  const modelStatus = $('modelStatus');
  const modelStatusText = $('modelStatusText');
  const errorBox = $('errorBox');
  const weedCountEl = $('weedCount');
  const cropCountEl = $('cropCount');
  const avgConfEl = $('avgConf');
  const verdict = $('verdict');
  const verdictText = $('verdictText');
  const confSlider = $('confSlider');
  const confValue = $('confValue');
  const detectionList = $('detectionList');
  const btnCamera = $('btnCamera');
  const btnCapture = $('btnCapture');
  const btnStop = $('btnStop');
  const fileInput = $('fileInput');
  const btnSave = $('btnSave');
  const btnRetake = $('btnRetake');
  const btnApplyToSection = $('btnApplyToSection');
  const btnClearMap = $('btnClearMap');
  const btnClearHistory = $('btnClearHistory');
  const fieldMapEl = $('fieldMap');
  const selectedSectionLabel = $('selectedSectionLabel');
  const mapRows = $('mapRows');
  const mapCols = $('mapCols');
  const langToggle = $('langToggle');
  const langLabel = $('langLabel');

  // -------------------- Utilities --------------------
  function t(key, vars) {
    const dict = I18N[state.lang] || I18N.en;
    let s = dict[key] != null ? dict[key] : (I18N.en[key] || key);
    if (vars) {
      Object.keys(vars).forEach(k => { s = s.replace('{' + k + '}', vars[k]); });
    }
    return s;
  }

  function applyI18n() {
    document.documentElement.lang = state.lang === 'kn' ? 'kn' : 'en';
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const key = el.getAttribute('data-i18n');
      const val = t(key);
      if (val.indexOf('<') !== -1) el.innerHTML = val;
      else el.textContent = val;
    });
    langLabel.textContent = state.lang === 'kn' ? 'ಕನ್ನಡ' : 'English';
  }

  function showError(msg) {
    errorBox.hidden = !msg;
    errorBox.textContent = msg || '';
  }

  function setLoading(on, msg) {
    loadingOverlay.hidden = !on;
    loadingText.textContent = msg || t('analyzing');
  }

  function setModelStatus(kind, msg) {
    modelStatus.setAttribute('data-state', kind);
    modelStatusText.textContent = msg;
  }

  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }

  function nowLabel(ts) {
    const d = new Date(ts);
    return d.toLocaleString(state.lang === 'kn' ? 'kn-IN' : 'en-IN', {
      day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit'
    });
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }
  // -------------------- Persistence --------------------
  function loadHistory() {
    try { return JSON.parse(localStorage.getItem(STORAGE_KEYS.history) || '[]'); }
    catch { return []; }
  }
  function saveHistory() {
    localStorage.setItem(STORAGE_KEYS.history, JSON.stringify(state.history.slice(0, 30)));
  }
  function loadMap() {
    try {
      const m = JSON.parse(localStorage.getItem(STORAGE_KEYS.map));
      if (m && m.rows && m.cols && Array.isArray(m.cells)) return m;
    } catch {}
    return makeMap(3, 3);
  }
  function makeMap(rows, cols) {
    const total = rows * cols;
    const cells = [];
    for (let i = 0; i < total; i++) cells.push({ id: i + 1, weedCount: null, cropCount: null, ts: null });
    return { rows, cols, cells };
  }
  function saveMap() { localStorage.setItem(STORAGE_KEYS.map, JSON.stringify(state.map)); }

  // -------------------- Model loading --------------------
  async function loadModelMeta() {
    try {
      const res = await fetch(MODEL_META_URL, { cache: 'no-store' });
      if (res.ok) {
        const meta = await res.json();
        if (meta.inputSize) state.modelMeta.inputSize = meta.inputSize;
        if (Array.isArray(meta.classes) && meta.classes.length) state.modelMeta.classes = meta.classes;
      }
    } catch { /* use defaults */ }
  }

  async function loadModel() {
    setModelStatus('loading', t('modelLoading'));
    await loadModelMeta();
    if (typeof ort === 'undefined') {
      throw new Error('onnxruntime-web failed to load. Check your internet connection.');
    }
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    // Try webgpu then wasm. WASM is the most compatible fallback.
    let lastErr = null;
    for (const ep of ['wasm']) {
      try {
        state.session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: [ep] });
        setModelStatus('ready', t('modelReady'));
        return;
      } catch (e) { lastErr = e; }
    }
    throw lastErr || new Error('Could not create inference session');
  }

  // -------------------- Image / camera --------------------
  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach(tr => tr.stop());
      state.stream = null;
    }
    video.srcObject = null;
    viewport.classList.remove('live');
    btnCapture.hidden = true;
    btnStop.hidden = true;
  }

  async function openCamera() {
    showError('');
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(t('camNotSupported'));
      return;
    }
    if (!window.isSecureContext) {
      showError(t('camHttps'));
      return;
    }
    stopCamera();
    try {
      const constraints = { video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false };
      state.stream = await navigator.mediaDevices.getUserMedia(constraints);
      video.srcObject = state.stream;
      await video.play();
      viewport.classList.add('live');
      viewport.classList.remove('has-photo');
      btnCapture.hidden = false;
      btnStop.hidden = false;
      clearOverlay();
    } catch (err) {
      const name = err && err.name;
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') showError(t('camPermission'));
      else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') showError(t('camNotFound'));
      else if (name === 'NotReadableError') showError(t('camError'));
      else showError(t('camError') + (err && err.message ? ' (' + err.message + ')' : ''));
    }
  }

  function capturePhoto() {
    if (!state.stream) return;
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) return;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, w, h);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    stopCamera();
    loadImageFromSrc(dataUrl, 'camera-capture.jpg').then(() => runDetection()).catch(err => showError(t('invalidImage')));
  }

  function handleFile(file) {
    if (!file) return;
    showError('');
    const reader = new FileReader();
    reader.onerror = () => showError(t('invalidImage'));
    reader.onload = (e) => {
      loadImageFromSrc(e.target.result, file.name)
        .then(() => runDetection())
        .catch(() => showError(t('invalidImage')));
    };
    reader.readAsDataURL(file);
  }

  function loadImageFromSrc(src, name) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        state.currentImage = { src, name: name || 'photo.jpg', width: img.naturalWidth, height: img.naturalHeight, element: img };
        photo.src = src;
        viewport.classList.add('has-photo');
        viewport.classList.remove('live');
        clearOverlay();
        resolve(img);
      };
      img.onerror = reject;
      img.src = src;
    });
  }

  function clearOverlay() {
    const ctx = overlay.getContext('2d');
    overlay.width = overlay.clientWidth * devicePixelRatio;
    overlay.height = overlay.clientHeight * devicePixelRatio;
    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    ctx.clearRect(0, 0, overlay.clientWidth, overlay.clientHeight);
  }
  // -------------------- Preprocess (letterbox, match YOLOv8) --------------------
  function letterbox(image, targetSize) {
    const iw = image.naturalWidth || image.width;
    const ih = image.naturalHeight || image.height;
    const scale = Math.min(targetSize / iw, targetSize / ih);
    const nw = Math.round(iw * scale);
    const nh = Math.round(ih * scale);
    const padX = Math.floor((targetSize - nw) / 2);
    const padY = Math.floor((targetSize - nh) / 2);

    const canvas = document.createElement('canvas');
    canvas.width = targetSize;
    canvas.height = targetSize;
    const ctx = canvas.getContext('2d');
    // YOLO letterbox uses gray (114,114,114)
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, targetSize, targetSize);
    ctx.drawImage(image, 0, 0, iw, ih, padX, padY, nw, nh);

    const imgData = ctx.getImageData(0, 0, targetSize, targetSize).data;
    const size = targetSize * targetSize;
    const float = new Float32Array(3 * size);
    // NCHW, RGB, 0-1
    for (let i = 0; i < size; i++) {
      const r = imgData[i * 4] / 255;
      const g = imgData[i * 4 + 1] / 255;
      const b = imgData[i * 4 + 2] / 255;
      float[i] = r;
      float[size + i] = g;
      float[2 * size + i] = b;
    }
    return { tensor: float, scale, padX, padY, nw, nh, iw, ih, targetSize };
  }

  // -------------------- Postprocess (YOLOv8 output [1, 4+nc, 8400]) --------------------
  function iou(a, b) {
    const x1 = Math.max(a.x1, b.x1);
    const y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2);
    const y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
    const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
    const union = areaA + areaB - inter;
    return union > 0 ? inter / union : 0;
  }

  function nms(boxes, iouThreshold) {
    const sorted = boxes.slice().sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (let i = 0; i < sorted.length; i++) {
      const a = sorted[i];
      let keep = true;
      for (let j = 0; j < kept.length; j++) {
        // Only suppress same class (common for crop/weed confusion near edges)
        if (a.cls === kept[j].cls && iou(a, kept[j]) > iouThreshold) { keep = false; break; }
      }
      if (keep) kept.push(a);
    }
    return kept;
  }

  function decodeYolo(outputData, dims, meta, confThreshold) {
    // dims expected [1, 4+nc, 8400] or [1, 8400, 4+nc]
    let channels, anchors, transposed;
    if (dims.length === 3) {
      if (dims[1] < dims[2]) { channels = dims[1]; anchors = dims[2]; transposed = false; }
      else { anchors = dims[1]; channels = dims[2]; transposed = true; }
    } else {
      throw new Error('Unexpected model output shape: ' + JSON.stringify(dims));
    }
    const numClasses = channels - 4;
    const boxes = [];
    const { scale, padX, padY, iw, ih } = meta;

    for (let i = 0; i < anchors; i++) {
      let x, y, w, h;
      let bestScore = -1;
      let bestClass = -1;
      if (transposed) {
        const base = i * channels;
        x = outputData[base];
        y = outputData[base + 1];
        w = outputData[base + 2];
        h = outputData[base + 3];
        for (let c = 0; c < numClasses; c++) {
          const score = outputData[base + 4 + c];
          if (score > bestScore) { bestScore = score; bestClass = c; }
        }
      } else {
        x = outputData[0 * anchors + i];
        y = outputData[1 * anchors + i];
        w = outputData[2 * anchors + i];
        h = outputData[3 * anchors + i];
        for (let c = 0; c < numClasses; c++) {
          const score = outputData[(4 + c) * anchors + i];
          if (score > bestScore) { bestScore = score; bestClass = c; }
        }
      }
      if (bestScore < confThreshold) continue;

      // xywh (center) in model space -> xyxy in original image space
      let x1 = (x - w / 2 - padX) / scale;
      let y1 = (y - h / 2 - padY) / scale;
      let x2 = (x + w / 2 - padX) / scale;
      let y2 = (y + h / 2 - padY) / scale;
      x1 = clamp(x1, 0, iw);
      y1 = clamp(y1, 0, ih);
      x2 = clamp(x2, 0, iw);
      y2 = clamp(y2, 0, ih);
      if (x2 - x1 < 1 || y2 - y1 < 1) continue;

      const label = state.modelMeta.classes[bestClass] || ('class' + bestClass);
      boxes.push({ x1, y1, x2, y2, conf: bestScore, cls: bestClass, label });
    }
    return nms(boxes, 0.45);
  }
  // -------------------- Inference --------------------
  async function runDetection() {
    if (!state.currentImage) { showError(t('loadImageFirst')); return; }
    if (!state.session) { showError(t('modelLoadError')); return; }
    showError('');
    setLoading(true, t('analyzing'));
    btnSave.disabled = true;

    // Let the UI paint the loading state
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));

    try {
      const inputSize = state.modelMeta.inputSize || DEFAULT_INPUT_SIZE;
      const prep = letterbox(state.currentImage.element, inputSize);
      const inputName = state.session.inputNames[0];
      const tensor = new ort.Tensor('float32', prep.tensor, [1, 3, inputSize, inputSize]);
      const feeds = {};
      feeds[inputName] = tensor;
      const results = await state.session.run(feeds);
      const outputName = state.session.outputNames[0];
      const output = results[outputName];
      state.rawOutput = { data: output.data, dims: output.dims, prep };
      applyThresholdAndRender();
    } catch (err) {
      console.error(err);
      showError(t('modelLoadError') + (err && err.message ? ' (' + err.message + ')' : ''));
      setVerdict('bad', t('verdictError'));
    } finally {
      setLoading(false);
    }
  }

  function applyThresholdAndRender() {
    if (!state.rawOutput) return;
    const { data, dims, prep } = state.rawOutput;
    const detections = decodeYolo(data, dims, prep, state.confThreshold);
    state.currentDetections = detections;

    const weedCount = detections.filter(d => isWeedLabel(d.label)).length;
    const cropCount = detections.filter(d => isCropLabel(d.label)).length;
    const avgConf = detections.length ? (detections.reduce((s, d) => s + d.conf, 0) / detections.length) : null;

    state.lastInference = {
      detections,
      weedCount,
      cropCount,
      avgConf,
      imageSrc: state.currentImage ? state.currentImage.src : null,
      name: state.currentImage ? state.currentImage.name : 'photo',
      ts: Date.now(),
      confThreshold: state.confThreshold
    };

    weedCountEl.textContent = String(weedCount);
    cropCountEl.textContent = String(cropCount);
    avgConfEl.textContent = avgConf == null ? '-' : Math.round(avgConf * 100) + '%';

    renderDetections(detections);
    drawBoxes(detections);
    updateVerdict(detections, weedCount, avgConf);
    btnSave.disabled = false;
    btnApplyToSection.disabled = false;
  }

  function isWeedLabel(label) { return /weed/i.test(label); }
  function isCropLabel(label) { return /crop/i.test(label); }

  function setVerdict(kind, msg) {
    verdict.setAttribute('data-kind', kind);
    verdictText.textContent = msg;
  }

  function updateVerdict(detections, weedCount, avgConf) {
    if (!detections.length) {
      // No detections: could be clear or could be unsure.
      // If model ran but nothing crossed threshold, suggest retake if confidence context is weak.
      // We use a simple heuristic: "not sure" when there were raw signals suppressed is not knowable here,
      // so be honest: "no weeds detected" + remind to check field.
      setVerdict('good', t('verdictClear'));
      return;
    }
    if (avgConf != null && avgConf < 0.45) {
      setVerdict('warn', t('verdictUnsure'));
      return;
    }
    if (weedCount > 0) {
      setVerdict('bad', t('verdictWeeds', { n: weedCount }));
    } else {
      setVerdict('good', t('verdictClear'));
    }
  }
  // -------------------- Rendering --------------------
  function renderDetections(detections) {
    detectionList.innerHTML = '';
    if (!detections.length) {
      const li = document.createElement('li');
      li.className = 'empty';
      li.textContent = state.rawOutput ? t('noDetections') : t('noDetectionsYet');
      detectionList.appendChild(li);
      return;
    }
    detections
      .slice()
      .sort((a, b) => b.conf - a.conf)
      .forEach((d) => {
        const li = document.createElement('li');
        li.className = 'det-item';
        const isWeed = isWeedLabel(d.label);
        const labelName = isWeed ? t('weed') : (isCropLabel(d.label) ? t('crop') : d.label);
        const pct = Math.round(d.conf * 100);
        li.innerHTML =
          '<div class="det-left">' +
            '<span class="det-badge ' + (isWeed ? 'weed' : 'crop') + '">' + escapeHtml(labelName) + '</span>' +
            '<div class="det-bar-wrap" aria-hidden="true"><div class="det-bar ' + (isWeed ? 'weed' : '') + '" style="width:' + pct + '%"></div></div>' +
          '</div>' +
          '<span class="det-conf">' + pct + '%</span>';
        detectionList.appendChild(li);
      });
  }

  function drawBoxes(detections) {
    const img = photo;
    const ctx = overlay.getContext('2d');
    const dpr = devicePixelRatio || 1;
    const displayW = viewport.clientWidth;
    const displayH = viewport.clientHeight;
    overlay.width = Math.round(displayW * dpr);
    overlay.height = Math.round(displayH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, displayW, displayH);

    if (!state.currentImage || !img.naturalWidth) return;

    // Compute the rendered image rectangle inside the viewport (object-fit: contain)
    const iw = img.naturalWidth;
    const ih = img.naturalHeight;
    const scale = Math.min(displayW / iw, displayH / ih);
    const rw = iw * scale;
    const rh = ih * scale;
    const ox = (displayW - rw) / 2;
    const oy = (displayH - rh) / 2;

    detections.forEach((d, idx) => {
      const isWeed = isWeedLabel(d.label);
      const color = isWeed ? '#e05a2b' : '#2f9a57';
      const fill = isWeed ? 'rgba(224,90,43,0.12)' : 'rgba(47,154,87,0.10)';
      const x = ox + d.x1 * scale;
      const y = oy + d.y1 * scale;
      const w = (d.x2 - d.x1) * scale;
      const h = (d.y2 - d.y1) * scale;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, Math.min(4, displayW / 220));
      ctx.fillStyle = fill;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);

      // Label tag
      const labelName = isWeed ? t('weed') : (isCropLabel(d.label) ? t('crop') : d.label);
      const text = labelName + ' ' + Math.round(d.conf * 100) + '%';
      ctx.font = '600 13px "Noto Sans", "Noto Sans Kannada", sans-serif';
      ctx.textBaseline = 'top';
      const padX = 6;
      const padY = 4;
      const metrics = ctx.measureText(text);
      const th = 18;
      const tw = metrics.width + padX * 2;
      let ty = y - th - 4;
      if (ty < 2) ty = y + 4;
      let tx = x;
      if (tx + tw > displayW - 2) tx = displayW - tw - 2;
      if (tx < 2) tx = 2;

      ctx.fillStyle = color;
      roundRect(ctx, tx, ty, tw, th + padY, 4);
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.fillText(text, tx + padX, ty + padY - 1);
      ctx.restore();
    });
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  window.addEventListener('resize', () => {
    if (state.currentDetections.length) drawBoxes(state.currentDetections);
    else clearOverlay();
  });
  // -------------------- Field map --------------------
  function renderMap() {
    fieldMapEl.innerHTML = '';
    fieldMapEl.style.gridTemplateColumns = 'repeat(' + state.map.cols + ', minmax(0, 1fr))';
    state.map.cells.forEach(cell => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'field-cell' + (cell.id === state.selectedSection ? ' selected' : '');
      btn.dataset.level = levelForCount(cell.weedCount);
      btn.setAttribute('role', 'gridcell');
      btn.setAttribute('aria-label', t('section') + ' ' + cell.id);
      const val = cell.weedCount == null ? t('notScanned') : (cell.weedCount + ' ' + t('weedsLabel'));
      const sub = cell.weedCount == null ? '' : (cell.cropCount + ' ' + t('cropsLabel'));
      btn.innerHTML =
        '<span class="cell-num">' + t('section') + ' ' + cell.id + '</span>' +
        '<span class="cell-val">' + escapeHtml(String(val)) + '</span>' +
        '<span class="cell-sub">' + escapeHtml(String(sub)) + '</span>';
      btn.addEventListener('click', () => {
        state.selectedSection = cell.id;
        selectedSectionLabel.textContent = String(cell.id);
        renderMap();
      });
      fieldMapEl.appendChild(btn);
    });
    selectedSectionLabel.textContent = String(state.selectedSection);
  }

  function levelForCount(n) {
    if (n == null) return 'none';
    if (n === 0) return 'clear';
    if (n <= 2) return 'low';
    if (n <= 5) return 'med';
    return 'high';
  }

  function applyResultToSection() {
    if (!state.lastInference) { showError(t('loadImageFirst')); return; }
    const cell = state.map.cells.find(c => c.id === state.selectedSection);
    if (!cell) return;
    cell.weedCount = state.lastInference.weedCount;
    cell.cropCount = state.lastInference.cropCount;
    cell.ts = Date.now();
    saveMap();
    renderMap();
  }

  function rebuildMap() {
    const rows = clamp(parseInt(mapRows.value, 10) || 3, 2, 4);
    const cols = clamp(parseInt(mapCols.value, 10) || 3, 2, 5);
    const next = makeMap(rows, cols);
    // preserve existing cells by id
    next.cells.forEach(c => {
      const old = state.map.cells.find(o => o.id === c.id);
      if (old) { c.weedCount = old.weedCount; c.cropCount = old.cropCount; c.ts = old.ts; }
    });
    state.map = next;
    if (state.selectedSection > next.cells.length) state.selectedSection = 1;
    saveMap();
    renderMap();
  }

  function clearMap() {
    state.map = makeMap(state.map.rows, state.map.cols);
    state.selectedSection = 1;
    saveMap();
    renderMap();
  }

  // -------------------- History --------------------
  function renderHistory() {
    historyList.innerHTML = '';
    if (!state.history.length) {
      const p = document.createElement('p');
      p.className = 'empty';
      p.textContent = t('noHistory');
      historyList.appendChild(p);
      return;
    }
    state.history.forEach(item => {
      const row = document.createElement('div');
      row.className = 'history-item';
      const badgeKind = item.weedCount === 0 ? 'good' : (item.weedCount <= 2 ? 'warn' : 'bad');
      const badgeText = item.weedCount === 0 ? t('legendClear') : (item.weedCount + ' ' + t('weedsLabel'));
      row.innerHTML =
        '<img class="history-thumb" src="' + escapeHtml(item.thumb || item.imageSrc || '') + '" alt="">' +
        '<div class="history-meta">' +
          '<p class="history-title">' + escapeHtml(item.name || t('section')) + '</p>' +
          '<p class="history-sub">' + escapeHtml(nowLabel(item.ts)) + ' · ' + item.cropCount + ' ' + escapeHtml(t('cropsLabel')) +
            (item.avgConf != null ? ' · ' + Math.round(item.avgConf * 100) + '%': '') + '</p>' +
        '</div>' +
        '<span class="history-badge ' + badgeKind + '">' + escapeHtml(badgeText) + '</span>';
      historyList.appendChild(row);
    });
  }

  function saveCurrentResult() {
    if (!state.lastInference) { showError(t('nothingToSave')); return; }
    const item = {
      id: uid(),
      ts: Date.now(),
      name: state.lastInference.name || 'photo',
      weedCount: state.lastInference.weedCount,
      cropCount: state.lastInference.cropCount,
      avgConf: state.lastInference.avgConf,
      confThreshold: state.lastInference.confThreshold,
      thumb: makeThumbnail(state.lastInference.imageSrc, 160)
    };
    state.history.unshift(item);
    state.history = state.history.slice(0, 30);
    saveHistory();
    renderHistory();
    // small confirmation via verdict
    const prev = verdictText.textContent;
    setVerdict('good', t('saved') + '. ' + prev);
  }

  function makeThumbnail(src, maxW) {
    try {
      const img = state.currentImage && state.currentImage.element;
      if (!img || !img.naturalWidth) return src;
      const scale = Math.min(1, maxW / img.naturalWidth);
      const w = Math.round(img.naturalWidth * scale);
      const h = Math.round(img.naturalHeight * scale);
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      c.getContext('2d').drawImage(img, 0, 0, w, h);
      return c.toDataURL('image/jpeg', 0.72);
    } catch { return null; }
  }

  function clearHistory() {
    state.history = [];
    saveHistory();
    renderHistory();
  }
  // -------------------- Actions --------------------
  function resetScan() {
    stopCamera();
    state.currentImage = null;
    state.currentDetections = [];
    state.rawOutput = null;
    state.lastInference = null;
    photo.removeAttribute('src');
    photo.style.display = 'none';
    viewport.classList.remove('has-photo');
    viewport.classList.remove('live');
    placeholder.style.display = '';
    clearOverlay();
    weedCountEl.textContent = '0';
    cropCountEl.textContent = '0';
    avgConfEl.textContent = '-';
    setVerdict('neutral', t('verdictIdle'));
    renderDetections([]);
    btnSave.disabled = true;
    btnApplyToSection.disabled = true;
    showError('');
  }

  function syncConfUi() {
    confSlider.value = String(Math.round(state.confThreshold * 100));
    confValue.textContent = Math.round(state.confThreshold * 100) + '%';
  }

  function onConfChange() {
    state.confThreshold = clamp(parseInt(confSlider.value, 10) / 100, 0.1, 0.9);
    confValue.textContent = Math.round(state.confThreshold * 100) + '%';
    localStorage.setItem(STORAGE_KEYS.conf, String(state.confThreshold));
    if (state.rawOutput) applyThresholdAndRender();
  }

  function toggleLang() {
    state.lang = state.lang === 'en' ? 'kn' : 'en';
    localStorage.setItem(STORAGE_KEYS.lang, state.lang);
    applyI18n();
    // refresh dynamic text
    syncConfUi();
    renderMap();
    renderHistory();
    if (state.lastInference) {
      renderDetections(state.currentDetections);
      drawBoxes(state.currentDetections);
      updateVerdict(state.currentDetections, state.lastInference.weedCount, state.lastInference.avgConf);
    } else {
      setVerdict('neutral', t('verdictIdle'));
      renderDetections([]);
    }
    // keep model status text in sync
    if (state.session) setModelStatus('ready', t('modelReady'));
    else if (modelStatus.getAttribute('data-state') === 'error') setModelStatus('error', t('modelError'));
    else setModelStatus('loading', t('modelLoading'));
  }

  // -------------------- Wire up --------------------
  function bindEvents() {
    btnCamera.addEventListener('click', openCamera);
    btnCapture.addEventListener('click', capturePhoto);
    btnStop.addEventListener('click', stopCamera);
    fileInput.addEventListener('change', (e) => {
      const f = e.target.files && e.target.files[0];
      handleFile(f);
      fileInput.value = '';
    });
    btnSave.addEventListener('click', saveCurrentResult);
    btnRetake.addEventListener('click', resetScan);
    btnApplyToSection.addEventListener('click', () => { applyResultToSection(); });
    btnClearMap.addEventListener('click', clearMap);
    btnClearHistory.addEventListener('click', clearHistory);
    confSlider.addEventListener('input', onConfChange);
    mapRows.addEventListener('change', rebuildMap);
    mapCols.addEventListener('change', rebuildMap);
    langToggle.addEventListener('click', toggleLang);

    // Mobile nav
    const navToggle = $('navToggle');
    const mainNav = $('mainNav');
    if (navToggle && mainNav) {
      navToggle.addEventListener('click', () => {
        const open = mainNav.classList.toggle('open');
        navToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      });
      mainNav.querySelectorAll('a[href^="#"]').forEach((a) => {
        a.addEventListener('click', () => {
          mainNav.classList.remove('open');
          navToggle.setAttribute('aria-expanded', 'false');
        });
      });
    }

    // Redraw boxes when image layout changes (e.g. after load)
    photo.addEventListener('load', () => {
      if (state.currentDetections.length) drawBoxes(state.currentDetections);
    });
  }

  async function init() {
    applyI18n();
    syncConfUi();
    bindEvents();
    renderMap();
    renderHistory();
    renderDetections([]);
    setVerdict('neutral', t('verdictIdle'));

    // Unregister any old service worker from previous PWA version
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.getRegistrations().then((regs) => {
        regs.forEach((r) => r.unregister());
      }).catch(() => {});
    }

    try {
      await loadModel();
    } catch (err) {
      console.error('Model load failed', err);
      setModelStatus('error', t('modelError'));
      showError(t('modelLoadError') + (err && err.message ? ' (' + err.message + ')' : ''));
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

})();
