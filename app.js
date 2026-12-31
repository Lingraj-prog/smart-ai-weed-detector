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
    conf: 'sawd_conf',
    locations: 'sawd_locations',
    supabaseUrl: 'sawd_supabase_url',
    supabaseAnonKey: 'sawd_supabase_anon_key',
    syncConsent: 'sawd_sync_consent',
    growthStage: 'sawd_growth_stage',
    intercropped: 'sawd_intercropped',
    theme: 'sawd_theme'
  };

  // -------------------- i18n --------------------
  const I18N = {
    en: {
      appName: 'Smart AI Weed Detector',
      tagline: 'For Chamarajanagar & Mysore farmers',
      langAlt: '/ ಕನ್ನಡ',
      navHome: 'Home',
      navDetect: 'Detect',
      navMap: 'Location map',
      navDrone: 'Drone simulation',
      navAbout: 'About Project',
      navContact: 'Contact',
      navMenu: 'Open menu',
      langToggleLabel: 'Switch language',
      themeToDark: 'Switch to dark mode',
      themeToLight: 'Switch to light mode',
      heroSliderLabel: 'Field photo examples',
      heroPrev: 'Previous slide',
      heroNext: 'Next slide',
      heroDotsLabel: 'Choose slide',
      heroSlide1: 'Slide 1 of 3: 3D field illustration',
      heroSlide2: 'Slide 2 of 3: sample field photo',
      heroSlide3: 'Slide 3 of 3: sample field photo',
      heroEyebrow: 'On-device AI for farmers',
      heroTitle: 'Smart AI Weed Detector',
      heroSub: 'Take or upload a field photo to spot likely weeds.',
      heroCta: 'Start Detection',
      heroCta2: 'How it works',
      heroPoint1: 'Free to use',
      heroPoint2: 'Works on phone',
      heroPoint3: 'English & Kannada',
      mockLabel: 'Photo scan',
      heroFieldAlt: 'Isometric 3D farm soil with rows of broad dark green crops and spiky yellow-green weeds; green Crop 92% and red Weed 86% detection boxes.',
      heroSampleAlt1: 'Sample field photo showing crop plants growing among weeds.',
      heroSampleAlt2: 'Sample close-up field photo of green crop leaves and weeds.',
      weedsFound: 'Weeds found',
      cropsFound: 'Crops found',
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
      adviceTitle: 'Advice (demo)',
      advicePrototypeNote: 'Prototype guidance only',
      adviceStageLabel: 'Growth stage',
      adviceStageUnknown: 'Unknown',
      adviceStageSeedling: 'Seedling',
      adviceStageVegetative: 'Vegetative',
      adviceStageFlowering: 'Flowering',
      adviceIntercropped: 'Intercropped field',
      adviceNoDetection: 'Run a scan to see advice.',
      adviceAskCloser: 'Nothing was detected. Please take a closer, clearer photo and scan again.',
      adviceZero: 'No weeds detected. Check again in 7 days.',
      adviceLow: 'Remove by hand and watch that area.',
      adviceMed: 'Hand weed or hoe soon, before the weeds set seed.',
      adviceHigh: 'Weed this section first and consult the local KVK.',
      adviceTipsLabel: 'Tips for your field',
      adviceStageTipUnknown: 'Select the crop\'s growth stage for a matching tip.',
      adviceStageTipSeedling: 'Seedling stage: small weeds are easy to pull by hand; take care not to disturb the crop roots.',
      adviceStageTipVegetative: 'Vegetative stage: remove weeds before they grow big and take water and nutrients from the crop.',
      adviceStageTipFlowering: 'Flowering stage: pull weeds gently by hand without disturbing the crop.',
      adviceIntercropTip: 'Intercropped field: remove weeds by hand between rows so the other crop is not damaged.',
      step2: 'Step 2',
      mapTitle: 'Field map',
      mapSub: 'Mark each section of your field. Tap a section, then scan a photo for it. Colours show weed level.',
      rows: 'Rows',
      cols: 'Cols',
      legendNone: 'Not scanned',
      legendClear: 'No weeds detected',
      legendLow: '1-2 weeds',
      legendMed: '3-5 weeds',
      legendHigh: '6+ weeds',
      selectedSection: 'Selected section:',
      applyToSection: 'Apply current result to section',
      clearMap: 'Clear map',
      mapNote: 'Map is saved on this device.',
      section: 'Section',
      notScanned: 'Not scanned',
      weedsLabel: 'weeds',
      cropsLabel: 'crops',
      step3: 'Step 3',
      liveMapTitle: 'Location map',
      liveMapSub: 'OpenStreetMap shows saved scans. Live location is requested only when you tap Start.',
      startLocation: 'Start live location',
      stopLocation: 'Stop',
      locationIdle: 'Live location is off.',
      locationStarting: 'Asking for location permission…',
      locationWatching: 'Live location is on.',
      locationDenied: 'Location permission denied. Camera detection and photo upload still work.',
      locationUnavailable: 'GPS location unavailable. Camera detection and photo upload still work.',
      locationTimeout: 'Could not get a GPS fix. Camera detection and photo upload still work.',
      locationUnsupported: 'This browser cannot track location. Camera detection and photo upload still work.',
      locationStopped: 'Live location stopped.',
      locationOffline: 'Offline: map tiles may not load. Detection and upload still work.',
      mapUnavailable: 'Map library unavailable offline. Detection and upload still work.',
      accuracyNone: 'Accuracy: not available',
      accuracyMetres: 'Accuracy: {n} metres',
      mapHint: 'Uploaded photos never get your current location automatically. Tap the map to set a location for an uploaded photo.',
      mapLocationSet: 'Location set on the map for this scan.',
      mapLocationWaiting: 'Tap the map to set this uploaded photo’s location.',
      markerWeeds: 'Weeds detected',
      markerUnsure: 'Not sure',
      markerNone: 'No weeds detected',
      markerPopupTitle: 'Scan location',
      markerDate: 'Date',
      markerWeedsLabel: 'Weeds',
      markerCropsLabel: 'Crops',
      markerVerdict: 'Result',
      markerPending: 'Location selected; save this scan to add it to history.',
      supabaseTitle: 'Optional Supabase sync',
      supabaseSub: 'Locations stay on this device. Sync is manual, needs your consent, and needs Row Level Security enabled on the server.',
      supabaseUrl: 'Project URL',
      supabaseUrlPlaceholder: 'https://your-project.supabase.co',
      supabaseAnonKey: 'Publishable / anon key',
      supabaseAnonKeyPlaceholder: 'Anon key only; never use a secret key',
      syncConsent: 'I consent to syncing saved scan locations to my Supabase project.',
      syncNow: 'Sync locations now',
      syncIdle: 'Supabase is not connected.',
      syncNeedConfig: 'Enter your project URL and anon key first. Never use a secret key.',
      syncNeedConsent: 'Tick the consent box before syncing.',
      syncNoLocations: 'No saved scan locations to sync.',
      syncing: 'Syncing…',
      syncDone: 'Synced {n} saved scan locations.',
      syncFailed: 'Sync failed. Your device history is still safe.',
      step4: 'Step 4',
      historyTitle: 'Scan history',
      historySub: 'Saved on this device only. Useful to track a field over time.',
      deleteHistory: 'Delete history',
      noHistory: 'No saved scans yet.',
      saved: 'Saved',
      justNow: 'Just now',
      deleteHistoryConfirm: 'Delete saved history and all saved map locations from this device?',
      historyDeleted: 'History and saved locations deleted.',
      droneTitle: 'Drone simulation',
      droneSub: 'Simulation based on your field map. The virtual drone follows a lawn-mower route and sprays only weed-marked cells.',
      droneDisclaimer: 'Simulation only - not for real flights. No real drone control.',
      droneStart: 'Start simulation',
      dronePause: 'Pause',
      droneReset: 'Reset',
      droneSpeed: 'Speed',
      droneAreaSprayed: 'Area sprayed',
      droneBlanket: 'Blanket spraying (all cells)',
      droneSaved: 'Estimated saving',
      droneCells: 'cells',
      droneNoMap: 'Scan and apply results to the field map (Step 2) to run the simulation.',
      droneComplete: 'Simulation complete.',
      aboutTitle: 'How it works & limits',
      aboutHowTitle: 'On your device',
      aboutHowBody: 'The photo is analyzed in your browser using an AI model (YOLOv8n). Your photo is not uploaded to a server by this app.',
      aboutLimitsTitle: 'Limitations',
      aboutLimitsBody: 'The model was trained on a small dataset (about 400 images). It may miss weeds or confuse crops and weeds, especially in different crops, growth stages, light, or camera angles. A "not sure" result means you should retake a closer, clearer photo.',
      aboutSafetyTitle: 'Safety',
      aboutSafetyBody: 'Results are for guidance only. Always confirm in the field. This app does not recommend herbicides or chemicals. For treatment decisions, consult your local agriculture officer / KVK.',
      contactEyebrow: 'Contact',
      contactTitle: 'Get in touch',
      contactSub: 'Have feedback, field photos to test, or want to improve this project for local farmers? Reach out.',
      contactProjectTitle: 'Project',
      contactProjectArea: 'Chamarajanagar & Mysore, Karnataka',
      contactGithubTitle: 'GitHub',
      contactGithubSub: 'Report issues or suggest improvements.',
      contactNoteTitle: 'For farmers',
      contactNoteBody: 'For crop treatment decisions, please confirm results in the field and consult your local agriculture officer or KVK.',
      footerModel: 'Model:',
      footerCredit: 'Built for farmers in Chamarajanagar & Mysore. Runs on-device — no paid API.',
      weed: 'Weed',
      crop: 'Crop',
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
      appName: 'ಸ್ಮಾರ್ಟ್ AI ಕಳೆ ಪತ್ತೆಕಾರಕ',
      tagline: 'ಚಾಮರಾಜನಗರ ಮತ್ತು ಮೈಸೂರು ರೈತರಿಗಾಗಿ',
      langAlt: '/ English',
      navHome: 'ಮುಖಪುಟ',
      navDetect: 'ಪರಿಶೀಲಿಸಿ',
      navMap: 'ಸ್ಥಳ ನಕ್ಷೆ',
      navDrone: 'ಡ್ರೋನ್ ಪ್ರದರ್ಶನ',
      navAbout: 'ಯೋಜನೆಯ ಬಗ್ಗೆ',
      navContact: 'ಸಂಪರ್ಕ',
      navMenu: 'ಮೆನು ತೆರೆಯಿರಿ',
      langToggleLabel: 'ಭಾಷೆ ಬದಲಾಯಿಸಿ',
      themeToDark: 'ಕತ್ತಲೆ ಮೋಡ್‍ಗೆ ಬದಲಾಯಿಸಿ',
      themeToLight: 'ಬೆಳಕಿನ ಮೋಡ್‍ಗೆ ಬದಲಾಯಿಸಿ',
      heroSliderLabel: 'ಹೊಲದ ಫೋಟೋ ಉದಾಹರಣೆಗಳು',
      heroPrev: 'ಹಿಂದಿನ ಚಿತ್ರ',
      heroNext: 'ಮುಂದಿನ ಚಿತ್ರ',
      heroDotsLabel: 'ಚಿತ್ರ ಆಯ್ಕೆಮಾಡಿ',
      heroSlide1: 'ಚಿತ್ರ 1 / 3: 3D ಹೊಲದ ಚಿತ್ರ',
      heroSlide2: 'ಚಿತ್ರ 2 / 3: ಹೊಲದ ಮಾದರಿ ಫೋಟೋ',
      heroSlide3: 'ಚಿತ್ರ 3 / 3: ಹೊಲದ ಮಾದರಿ ಫೋಟೋ',
      heroEyebrow: 'ರೈತರಿಗೆ ಸಾಧನದಲ್ಲೇ AI',
      heroTitle: 'ಸ್ಮಾರ್ಟ್ AI ಕಳೆ ಪತ್ತೆಕಾರಕ',
      heroSub: 'ಹೊಲದ ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ ಅಥವಾ ಅಪ್‍ಲೋಡ್ ಮಾಡಿ; ಕಳೆಗಳನ್ನು ಗುರುತಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ.',
      heroCta: 'ಪರಿಶೀಲನೆ ಪ್ರಾರಂಭಿಸಿ',
      heroCta2: 'ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ',
      heroPoint1: 'ಉಚಿತವಾಗಿ ಬಳಸಬಹುದು',
      heroPoint2: 'ಫೋನ್‍ನಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತದೆ',
      heroPoint3: 'ಇಂಗ್ಲಿಷ್ ಮತ್ತು ಕನ್ನಡ',
      mockLabel: 'ಫೋಟೋ ಪರಿಶೀಲನೆ',
      heroFieldAlt: 'ಅಗಲವಾದ ಗಾಢ ಹಸಿರು ಎಲೆಯ ಬೆಳೆಗಳ ಸಾಲುಗಳು ಮತ್ತು ಮುಳ್ಳಿನ ಹಳದಿ-ಹಸಿರು ಕಳೆಗಳಿರುವ 3D ಹೊಲದ ಚಿತ್ರ; ಹಸಿರು "Crop 92%" ಮತ್ತು ಕೆಂಪು "Weed 86%" ಪತ್ತೆ ಪೆಟ್ಟಿಗೆಗಳು.',
      heroSampleAlt1: 'ಕಳೆಗಳ ನಡುವೆ ಬೆಳೆಯುತ್ತಿರುವ ಬೆಳೆ ಸಸ್ಯಗಳ ಹೊಲದ ಮಾದರಿ ಫೋಟೋ.',
      heroSampleAlt2: 'ಹಸಿರು ಬೆಳೆ ಎಲೆಗಳು ಮತ್ತು ಕಳೆಗಳ ಹತ್ತಿರದ ಹೊಲದ ಮಾದರಿ ಫೋಟೋ.',
      weedsFound: 'ಕಂಡುಬಂದ ಕಳೆಗಳು',
      cropsFound: 'ಕಂಡುಬಂದ ಬೆಳೆಗಳು',
      safetyBanner: 'ಈ ಸಾಧನವು ಫೋಟೋದಲ್ಲಿ ಕಳೆಗಳನ್ನು ಗುರುತಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ. ಇದು ತಪ್ಪು ಮಾಡಬಹುದು. <strong>ಯಾವುದೇ ಕ್ರಮ ತೆಗೆದುಕೊಳ್ಳುವ ಮೊದಲು ನಿಮ್ಮ ಹೊಲವನ್ನು ನೀವೇ ಪರಿಶೀಲಿಸಿ.</strong> ಯಾವುದೇ ಗೊಬ್ಬರ/ರಾಸಾಯನಿಕ ಸಲಹೆ ನೀಡಲಾಗುವುದಿಲ್ಲ.',
      step1: 'ಹಂತ 1',
      detectorTitle: 'ಸಸ್ಯದ ಫೋಟೋ ಪರಿಶೀಲಿಸಿ',
      detectorSub: 'ಸಸ್ಯದ ಹತ್ತಿರ ಸ್ಪಷ್ಟ ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ. ಒಳ್ಳೆಯ ಬೆಳಕು ಉತ್ತಮ ಫಲಿತಾಂಶ ನೀಡುತ್ತದೆ.',
      modelLoading: 'AI ಮಾದರಿ ಲೋಡ್ ಆಗುತ್ತಿದೆ…',
      modelReady: 'AI ಮಾದರಿ ಸಿದ್ಧವಾಗಿದೆ',
      modelError: 'ಮಾದರಿ ಲೋಡ್ ಆಗಲಿಲ್ಲ',
      placeholderTitle: 'ಫೋಟೋ ಇಲ್ಲಿ ಕಾಣಿಸುತ್ತದೆ',
      placeholderSub: 'ಕ್ಯಾಮೆರಾ ಬಳಸಿ ಅಥವಾ ಗ್ಯಾಲರಿಯಿಂದ ಫೋಟೋ ಅಪ್‍ಲೋಡ್ ಮಾಡಿ',
      analyzing: 'ಫೋಟೋ ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ…',
      openCamera: 'ಕ್ಯಾಮೆರಾ ತೆರೆಯಿರಿ',
      capture: 'ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ',
      stopCamera: 'ಕ್ಯಾಮೆರಾ ನಿಲ್ಲಿಸಿ',
      uploadPhoto: 'ಫೋಟೋ ಅಪ್‍ಲೋಡ್',
      cameraHelp: 'ಕ್ಯಾಮೆರಾಗೆ HTTPS ಮತ್ತು ನಿಮ್ಮ ಅನುಮತಿ ಬೇಕು. ತೆರೆಯದಿದ್ದರೆ, "ಫೋಟೋ ಅಪ್‍ಲೋಡ್" ಬಳಸಿ.',
      avgConfidence: 'ಸರಾಸರಿ ನಂಬಿಕೆ',
      verdictIdle: 'ಪ್ರಾರಂಭಿಸಲು ಫೋಟೋ ಅಪ್‍ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ತೆಗೆದುಕೊಳ್ಳಿ.',
      verdictClear: 'ಕಳೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ. ಆದರೂ ಹೊಲವನ್ನು ನೀವೇ ಪರಿಶೀಲಿಸಿ — ಮಾದರಿ ಸಣ್ಣ ಕಳೆಗಳನ್ನು ಬಿಡಬಹುದು.',
      verdictWeeds: '{n} ಕಳೆ(ಗಳು) ಕಂಡುಬಂದಿವೆ. ಯಾವುದೇ ಕ್ರಮ ತೆಗೆದುಕೊಳ್ಳುವ ಮೊದಲು ಹೊಲದಲ್ಲಿ ಈ ಸ್ಥಳಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.',
      verdictUnsure: 'ಖಚಿತವಿಲ್ಲ. ಫೋಟೋ ಅಸ್ಪಷ್ಟವಾಗಿರಬಹುದು, ದೂರದಿಂದ ಇರಬಹುದು, ಅಥವಾ ಮಾದರಿ ಕಲಿತ ಚಿತ್ರಗಳಿಗೆ ಭಿನ್ನವಾಗಿರಬಹುದು. ದಯವಿಟ್ಟು ಹತ್ತಿರದಿಂದ, ಸ್ಪಷ್ಟ ಬೆಳಕಿನಲ್ಲಿ ಮತ್ತೆ ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ.',
      verdictError: 'ಈ ಫೋಟೋವನ್ನು ಪರಿಶೀಲಿಸಲಾಗಲಿಲ್ಲ. ಬೇರೆ ಫೋಟೋ ಪ್ರಯತ್ನಿಸಿ.',
      confLabel: 'ನಂಬಿಕೆ ಮಿತಿ',
      confHint: 'ಕಡಿಮೆ ಮಿತಿ ಹೆಚ್ಚು ಗುರುತುಗಳನ್ನು ತೋರಿಸುತ್ತದೆ (ತಪ್ಪುಗಳೂ ಇರಬಹುದು). ಹೆಚ್ಚು ಮಿತಿ ಕೇವಲ ಖಚಿತವಾದವುಗಳನ್ನು ತೋರಿಸುತ್ತದೆ.',
      detectionsTitle: 'ಗುರುತುಗಳು',
      noDetectionsYet: 'ಇನ್ನೂ ಯಾವುದೇ ಗುರುತುಗಳಿಲ್ಲ.',
      noDetections: 'ನಂಬಿಕೆ ಮಿತಿಗಿಂತ ಮೇಲೆ ಯಾವುದೇ ಸಸ್ಯಗಳು ಕಂಡುಬಂದಿಲ್ಲ.',
      saveResult: 'ಇತಿಹಾಸದಲ್ಲಿ ಉಳಿಸಿ',
      retake: 'ಅಳಿಸಿ / ಮತ್ತೆ ತೆಗೆದುಕೊಳ್ಳಿ',
      adviceTitle: 'ಸಲಹೆ (ಪ್ರದರ್ಶನ)',
      advicePrototypeNote: 'ಪ್ರದರ್ಶನಕ್ಕ ಮಾತ್ರದ ಸಲಹೆ',
      adviceStageLabel: 'ಬೆಳೆಯ ಹಂತ',
      adviceStageUnknown: 'ಗೊತ್ತಿಲ್ಲ',
      adviceStageSeedling: 'ಮೊಳಕೆ',
      adviceStageVegetative: 'ಬೆಳವಣಿಗೆ',
      adviceStageFlowering: 'ಹೂವು / ಹಣ್ಣು',
      adviceIntercropped: 'ಮಿಶ್ರ ಬೆಳೆಯ ಹೊಲ',
      adviceNoDetection: 'ಸಲಹೆ ನೋಡಲು ಮೊದಲು ಫೋಟೋ ಪರಿಶೀಲಿಸಿ.',
      adviceAskCloser: 'ಏನೂ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು ಹತ್ತಿರದಿಂದ, ಸ್ಪಷ್ಟವಾಗಿ ಮತ್ತೆ ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ.',
      adviceZero: 'ಕಳೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ. 7 ದಿನಗಳ ನಂತರ ಮತ್ತೆ ಪರಿಶೀಲಿಸಿ.',
      adviceLow: '1–2 ಕಳೆಗಳನ್ನು ಕೈಯಿಂದ ತೆಗೆದು ಆ ಜಾಗವನ್ನು ಗಮನಿಸಿ.',
      adviceMed: 'ಬೇಗ ಕೈಯಿಂದ ಅಥವಾ ಕುಂಟೆಯಿಂದ ಕಳೆ ತೆಗೆಯಿರಿ; ಕಳೆಗಳು ಬೀಜ ಬಿಡುವ ಮುನ್ನ ತೆಗೆಯಿರಿ.',
      adviceHigh: 'ಈ ಭಾಗವನ್ನು ಮೊದಲು ಕಳೆ ತೆಗೆಯಿರಿ ಮತ್ತು ಸ್ಥಳೀಯ KVK ಅನ್ನು ಸಂಪರ್ಕಿಸಿ.',
      adviceTipsLabel: 'ನಿಮ್ಮ ಹೊಲಕ್ಕೆ ಸಣ್ಣ ಸಲಹೆಗಳು',
      adviceStageTipUnknown: 'ಸರಿಯಾದ ಸಲಹೆ ಪಡೆಯಲು ಬೆಳೆಯ ಹಂತವನ್ನು ಆಯ್ಕೆ ಮಾಡಿ.',
      adviceStageTipSeedling: 'ಮೊಳಕೆ ಹಂತ: ಸಣ್ಣ ಕಳೆಗಳನ್ನು ಕೈಯಿಂದ ಎಳೆಯಬಹುದು; ಬೆಳೆಯ ಬೇರುಗಳಿಗೆ ತೊಂದರೆ ಮಾಡಬೇಡಿ.',
      adviceStageTipVegetative: 'ಬೆಳವಣಿಗೆ ಹಂತ: ಕಳೆಗಳು ದೊಡ್ಡದಾಗಿ ನೀರು ಮತ್ತು ಪೋಷಕಾಂಶಗಳನ್ನು ತೆಗೆದುಕೊಳ್ಳುವ ಮುನ್ನ ತೆಗೆಯಿರಿ.',
      adviceStageTipFlowering: 'ಹೂವು ಹಂತ: ಬೆಳೆಗೆ ತೊಂದರೆಯಾಗದಂತೆ ಕಳೆಗಳನ್ನು ಎಚ್ಚರಿಕೆಯಿಂದ ಕೈಯಿಂದ ತೆಗೆಯಿರಿ.',
      adviceIntercropTip: 'ಮಿಶ್ರ ಬೆಳೆ: ಇತರ ಬೆಳೆಗೆ ಹಾನಿಯಾಗದಂತೆ ಸಾಲುಗಳ ನಡುವೆ ಕೈಯಿಂದ ಕಳೆ ತೆಗೆಯಿರಿ.',
      step2: 'ಹಂತ 2',
      mapTitle: 'ಹೊಲ ನಕ್ಷೆ',
      mapSub: 'ನಿಮ್ಮ ಹೊಲದ ಪ್ರತಿಯೊಂದು ಭಾಗವನ್ನು ಗುರುತಿಸಿ. ಒಂದು ಭಾಗವನ್ನು ಟ್ಯಾಪ್ ಮಾಡಿ, ನಂತರ ಅದರ ಫೋಟೋ ಪರಿಶೀಲಿಸಿ. ಬಣ್ಣಗಳು ಕಳೆ ಮಟ್ಟವನ್ನು ತೋರಿಸುತ್ತವೆ.',
      rows: 'ಸಾಲುಗಳು',
      cols: 'ಕಾಲಂಗಳು',
      legendNone: 'ಪರಿಶೀಲಿಸಲಾಗಿಲ್ಲ',
      legendClear: 'ಕಳೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ',
      legendLow: '1-2 ಕಳೆ',
      legendMed: '3-5 ಕಳೆ',
      legendHigh: '6+ ಕಳೆ',
      selectedSection: 'ಆಯ್ಕೆ ಮಾಡಿದ ಭಾಗ:',
      applyToSection: 'ಈ ಫಲಿತಾಂಶವನ್ನು ಭಾಗಕ್ಕೆ ಅನ್ವಯಿಸಿ',
      clearMap: 'ನಕ್ಷೆ ಅಳಿಸಿ',
      mapNote: 'ನಕ್ಷೆ ಈ ಸಾಧನದಲ್ಲೇ ಉಳಿಯುತ್ತದೆ.',
      section: 'ಭಾಗ',
      notScanned: 'ಪರಿಶೀಲಿಸಲಾಗಿಲ್ಲ',
      weedsLabel: 'ಕಳೆಗಳು',
      cropsLabel: 'ಬೆಳೆಗಳು',
      step3: 'ಹಂತ 3',
      liveMapTitle: 'ಸ್ಥಳ ನಕ್ಷೆ',
      liveMapSub: 'ಉಳಿಸಿದ ಪರಿಶೀಲನೆಗಳನ್ನು OpenStreetMap ತೋರಿಸುತ್ತದೆ. ನೀವು Start ಒತ್ತಿದಾಗ ಮಾತ್ರ ಲೈವ್ ಸ್ಥಳ ಕೇಳಲಾಗುತ್ತದೆ.',
      startLocation: 'ಲೈವ್ ಸ್ಥಳ ಪ್ರಾರಂಭಿಸಿ',
      stopLocation: 'ನಿಲ್ಲಿಸಿ',
      locationIdle: 'ಲೈವ್ ಸ್ಥಳ ಆಫ್ ಆಗಿದೆ.',
      locationStarting: 'ಸ್ಥಳದ ಅನುಮತಿ ಕೇಳಲಾಗುತ್ತಿದೆ…',
      locationWatching: 'ಲೈವ್ ಸ್ಥಳ ಆನ್ ಆಗಿದೆ.',
      locationDenied: 'ಸ್ಥಳದ ಅನುಮತಿ ನಿರಾಕರಿಸಲಾಗಿದೆ. ಕ್ಯಾಮೆರಾ ಪರಿಶೀಲನೆ ಮತ್ತು ಫೋಟೋ ಅಪ್‍ಲೋಡ್ ಕೆಲಸ ಮಾಡುತ್ತವೆ.',
      locationUnavailable: 'GPS ಸ್ಥಳ ಲಭ್ಯವಿಲ್ಲ. ಕ್ಯಾಮೆರಾ ಪರಿಶೀಲನೆ ಮತ್ತು ಫೋಟೋ ಅಪ್‍ಲೋಡ್ ಕೆಲಸ ಮಾಡುತ್ತವೆ.',
      locationTimeout: 'GPS ಸಿಗಲಿಲ್ಲ. ಕ್ಯಾಮೆರಾ ಪರಿಶೀಲನೆ ಮತ್ತು ಫೋಟೋ ಅಪ್‍ಲೋಡ್ ಕೆಲಸ ಮಾಡುತ್ತವೆ.',
      locationUnsupported: 'ಈ ಬ್ರೌಸರ್ ಸ್ಥಳವನ್ನು ಟ್ರ್ಯಾಕ್ ಮಾಡಲಾಗದು. ಕ್ಯಾಮೆರಾ ಪರಿಶೀಲನೆ ಮತ್ತು ಫೋಟೋ ಅಪ್‍ಲೋಡ್ ಕೆಲಸ ಮಾಡುತ್ತವೆ.',
      locationStopped: 'ಲೈವ್ ಸ್ಥಳ ನಿಲ್ಲಿಸಲಾಗಿದೆ.',
      locationOffline: 'ಆಫ್‍ಲೈನ್: ನಕ್ಷೆ ಲೋಡ್ ಆಗದಿರಬಹುದು. ಪರಿಶೀಲನೆ ಮತ್ತು ಅಪ್‍ಲೋಡ್ ಕೆಲಸ ಮಾಡುತ್ತವೆ.',
      mapUnavailable: 'ನಕ್ಷೆ ಲೈಬ್ರರಿ ಆಫ್‍ಲೈನ್‍ನಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ. ಪರಿಶೀಲನೆ ಮತ್ತು ಅಪ್‍ಲೋಡ್ ಕೆಲಸ ಮಾಡುತ್ತವೆ.',
      accuracyNone: 'ನಿಖರತೆ: ಲಭ್ಯವಿಲ್ಲ',
      accuracyMetres: 'ನಿಖರತೆ: {n} ಮೀಟರ್',
      mapHint: 'ಅಪ್‍ಲೋಡ್ ಮಾಡಿದ ಫೋಟೋಗಳಿಗೆ ಪ್ರಸ್ತುತ ಸ್ಥಳ ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಸೇರುವುದಿಲ್ಲ. ಸ್ಥಳವನ್ನು ಹೊಂದಿಸಲು ನಕ್ಷೆಯನ್ನು ಟ್ಯಾಪ್ ಮಾಡಿ.',
      mapLocationSet: 'ಈ ಪರಿಶೀಲನೆಗಾಗಿ ನಕ್ಷೆಯಲ್ಲಿ ಸ್ಥಳ ಹೊಂದಿಸಲಾಗಿದೆ.',
      mapLocationWaiting: 'ಈ ಅಪ್‍ಲೋಡ್ ಮಾಡಿದ ಫೋಟೋದ ಸ್ಥಳವನ್ನು ಹೊಂದಿಸಲು ನಕ್ಷೆಯನ್ನು ಟ್ಯಾಪ್ ಮಾಡಿ.',
      markerWeeds: 'ಕಳೆಗಳು ಕಂಡುಬಂದಿವೆ',
      markerUnsure: 'ಖಚಿತವಿಲ್ಲ',
      markerNone: 'ಕಳೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ',
      markerPopupTitle: 'ಪರಿಶೀಲನೆ ಸ್ಥಳ',
      markerDate: 'ದಿನಾಂಕ',
      markerWeedsLabel: 'ಕಳೆಗಳು',
      markerCropsLabel: 'ಬೆಳೆಗಳು',
      markerVerdict: 'ಫಲಿತಾಂಶ',
      markerPending: 'ಸ್ಥಳ ಆಯ್ಕೆಮಾಡಲಾಗಿದೆ; ಇತಿಹಾಸಕ್ಕೆ ಸೇರಿಸಲು ಈ ಪರಿಶೀಲನೆಯನ್ನು ಉಳಿಸಿ.',
      supabaseTitle: 'ಐಚ್ಛಿಕ Supabase ಸಿಂಕ್',
      supabaseSub: 'ಸ್ಥಳಗಳು ಈ ಸಾಧನದಲ್ಲೇ ಉಳಿಯುತ್ತವೆ. ಸಿಂಕ್ ಹಸ್ತಚಾಲಿತ, ನಿಮ್ಮ ಒಪ್ಪಿಗೆ ಅಗತ್ಯ, ಮತ್ತು ಸರ್ವರ್‍ನಲ್ಲಿ Row Level Security ಸಕ್ರಿಯವಾಗಿರಬೇಕು.',
      supabaseUrl: 'ಪ್ರಾಜೆಕ್ಟ್ URL',
      supabaseUrlPlaceholder: 'https://your-project.supabase.co',
      supabaseAnonKey: 'Publishable / anon key',
      supabaseAnonKeyPlaceholder: 'Anon key ಮಾತ್ರ; secret key ಬಳಸಬೇಡಿ',
      syncConsent: 'ಉಳಿಸಿದ ಪರಿಶೀಲನೆ ಸ್ಥಳಗಳನ್ನು ನನ್ನ Supabase ಪ್ರಾಜೆಕ್ಟ್‍ಗೆ ಸಿಂಕ್ ಮಾಡಲು ನಾನು ಒಪ್ಪುತ್ತೇನೆ.',
      syncNow: 'ಸ್ಥಳಗಳನ್ನು ಈಗ ಸಿಂಕ್ ಮಾಡಿ',
      syncIdle: 'Supabase ಸಂಪರ್ಕಗೊಂಡಿಲ್ಲ.',
      syncNeedConfig: 'ಮೊದಲು ಪ್ರಾಜೆಕ್ಟ್ URL ಮತ್ತು anon key ನಮೂದಿಸಿ. Secret key ಬಳಸಬೇಡಿ.',
      syncNeedConsent: 'ಸಿಂಕ್ ಮಾಡುವ ಮೊದಲು ಒಪ್ಪಿಗೆ ಪೆಟ್ಟಿಗೆಯನ್ನು ಗುರುತಿಸಿ.',
      syncNoLocations: 'ಸಿಂಕ್ ಮಾಡಲು ಉಳಿಸಿದ ಸ್ಥಳಗಳಿಲ್ಲ.',
      syncing: 'ಸಿಂಕ್ ಆಗುತ್ತಿದೆ…',
      syncDone: '{n} ಉಳಿಸಿದ ಪರಿಶೀಲನೆ ಸ್ಥಳಗಳು ಸಿಂಕ್ ಆದವು.',
      syncFailed: 'ಸಿಂಕ್ ವಿಫಲವಾಯಿತು. ಸಾಧನದ ಇತಿಹಾಸ ಸುರಕ್ಷಿತವಾಗಿದೆ.',
      step4: 'ಹಂತ 4',
      historyTitle: 'ಪರಿಶೀಲನೆ ಇತಿಹಾಸ',
      historySub: 'ಈ ಸಾಧನದಲ್ಲಿ ಮಾತ್ರ ಉಳಿಯುತ್ತದೆ. ಹೊಲವನ್ನು ಕಾಲಾನಂತರದಲ್ಲಿ ಗಮನಿಸಲು ಉಪಯುಕ್ತ.',
      deleteHistory: 'ಇತಿಹಾಸ ಅಳಿಸಿ',
      noHistory: 'ಇನ್ನೂ ಉಳಿಸಿದ ಪರಿಶೀಲನೆಗಳಿಲ್ಲ.',
      saved: 'ಉಳಿಸಲಾಗಿದೆ',
      justNow: 'ಈಗಲೇ',
      deleteHistoryConfirm: 'ಈ ಸಾಧನದಲ್ಲಿರುವ ಉಳಿಸಿದ ಇತಿಹಾಸ ಮತ್ತು ನಕ್ಷೆ ಸ್ಥಳಗಳನ್ನು ಅಳಿಸುವುದೇ?',
      historyDeleted: 'ಇತಿಹಾಸ ಮತ್ತು ಉಳಿಸಿದ ಸ್ಥಳಗಳು ಅಳಿಸಲಾಗಿದೆ.',
      droneTitle: 'ಡ್ರೋನ್ ಪ್ರದರ್ಶನ',
      droneSub: 'ನಿಮ್ಮ ಹೊಲ ನಕ್ಷೆಯ ಆಧಾರದ ಮೇಲೆ ಪ್ರದರ್ಶನ. ಕಾಲ್ಪನಿಕ ಡ್ರೋನ್ ಸಾಲುಗಳಂತೆ ಹೋಗಿ ಕಳೆ ಗುರುತಿಸಿದ ಭಾಗಗಳಿಗೆ ಮಾತ್ರ ಸಿಂಪಡಿಸುತ್ತದೆ.',
      droneDisclaimer: 'ಪ್ರದರ್ಶನಕ್ಕ ಮಾತ್ರ - ನಿಜವಾದ ಹಾರಾಟಕ್ಕಲ್ಲ. ನಿಜವಾದ ಡ್ರೋನ್ ನಿಯಂತ್ರಣವಿಲ್ಲ.',
      droneStart: 'ಪ್ರದರ್ಶನ ಪ್ರಾರಂಭಿಸಿ',
      dronePause: 'ನಿಲ್ಲಿಸಿ',
      droneReset: 'ಮರುಹೊಂದಿಸಿ',
      droneSpeed: 'ವೇಗ',
      droneAreaSprayed: 'ಸಿಂಪಡಿಸಿದ ಭಾಗ',
      droneBlanket: 'ಎಲ್ಲ ಭಾಗಗಳಿಗೂ ಸಿಂಪಡಿಸುವುದು',
      droneSaved: 'ಅಂದಾಜು ಉಳಿತಾಯ',
      droneCells: 'ಭಾಗಗಳು',
      droneNoMap: 'ಪ್ರದರ್ಶನ ನಡೆಸಲು ಫೋಟೋ ಪರಿಶೀಲಿಸಿ, ಫಲಿತಾಂಶವನ್ನು ಹೊಲ ನಕ್ಷೆಗೆ (ಹಂತ 2) ಅನ್ವಯಿಸಿ.',
      droneComplete: 'ಪ್ರದರ್ಶನ ಮುಗಿಯಿತು.',
      aboutTitle: 'ಇದು ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ ಮತ್ತು ಮಿತಿಗಳು',
      aboutHowTitle: 'ನಿಮ್ಮ ಸಾಧನದಲ್ಲೇ',
      aboutHowBody: 'ಫೋಟೋವನ್ನು ನಿಮ್ಮ ಬ್ರೌಸರ್‍ನಲ್ಲೇ AI ಮಾದರಿ (YOLOv8n) ಬಳಸಿ ಪರಿಶೀಲಿಸಲಾಗುತ್ತದೆ. ಈ ಅಪ್ಲಿಕೇಶನ್ ನಿಮ್ಮ ಫೋಟೋವನ್ನು ಸರ್ವರ್‍ಗೆ ಅಪ್‍ಲೋಡ್ ಮಾಡುವುದಿಲ್ಲ.',
      aboutLimitsTitle: 'ಮಿತಿಗಳು',
      aboutLimitsBody: 'ಈ ಮಾದರಿಯನ್ನು ಸಣ್ಣ ಡೇಟಾಸೆಟ್‍ನಲ್ಲಿ (ಸುಮಾರು 400 ಚಿತ್ರಗಳು) ತರಬೇತಿ ಮಾಡಲಾಗಿದೆ. ವಿಭಿನ್ನ ಬೆಳೆಗಳು, ಬೆಳವಣಿಗೆ ಹಂತಗಳು, ಬೆಳಕು ಅಥವಾ ಕ್ಯಾಮೆರಾ ಕೋನಗಳಲ್ಲಿ ಇದು ಕಳೆಗಳನ್ನು ತಪ್ಪಿಸಬಹುದು ಅಥವಾ ಬೆಳೆ/ಕಳೆಗಳನ್ನು ಗೊಂದಲಗೊಳಿಸಬಹುದು. "ಖಚಿತವಿಲ್ಲ" ಎಂದರೆ ಹತ್ತಿರದಿಂದ ಸ್ಪಷ್ಟ ಫೋಟೋ ಮತ್ತೆ ತೆಗೆದುಕೊಳ್ಳಿ.',
      aboutSafetyTitle: 'ಸುರಕ್ಷತೆ',
      aboutSafetyBody: 'ಫಲಿತಾಂಶಗಳು ಮಾರ್ಗದರ್ಶನಕ್ಕೆ ಮಾತ್ರ. ಯಾವಾಗಲೂ ಹೊಲದಲ್ಲಿ ಖಚಿತಪಡಿಸಿ. ಈ ಅಪ್ಲಿಕೇಶನ್ ಗೊಬ್ಬರಗಳು ಅಥವಾ ರಾಸಾಯನಿಕಗಳನ್ನು ಶಿಫಾರಸು ಮಾಡುವುದಿಲ್ಲ. ಚಿಕಿತ್ಸೆಯ ನಿರ್ಧಾರಗಳಿಗೆ ನಿಮ್ಮ ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿ / KVK ಅನ್ನು ಸಂಪರ್ಕಿಸಿ.',
      contactEyebrow: 'ಸಂಪರ್ಕ',
      contactTitle: 'ಸಂಪರ್ಕಿಸಿ',
      contactSub: 'ಪ್ರತಿಕ್ರಿಯೆ, ಹೊಲದ ಫೋಟೋಗಳು ಅಥವಾ ಸ್ಥಳೀಯ ರೈತರಿಗೆ ಸುಧಾರಣೆಗಳಿದ್ದರೆ ನಮಗೆ ತಿಳಿಸಿ.',
      contactProjectTitle: 'ಯೋಜನೆ',
      contactProjectArea: 'ಚಾಮರಾಜನಗರ ಮತ್ತು ಮೈಸೂರು, ಕರ್ನಾಟಕ',
      contactGithubTitle: 'GitHub',
      contactGithubSub: 'ಸಮಸ್ಯೆ ವರದಿ ಮಾಡಿ ಅಥವಾ ಸುಧಾರಣೆ ಸೂಚಿಸಿ.',
      contactNoteTitle: 'ರೈತರಿಗೆ',
      contactNoteBody: 'ಬೆಳೆ ಚಿಕಿತ್ಸೆಯ ನಿರ್ಧಾರಗಳಿಗೆ ಫಲಿತಾಂಶವನ್ನು ಹೊಲದಲ್ಲಿ ಖಚಿತಪಡಿಸಿ, ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿ ಅಥವಾ KVK ಅನ್ನು ಸಂಪರ್ಕಿಸಿ.',
      footerModel: 'ಮಾದರಿ:',
      footerCredit: 'ಚಾಮರಾಜನಗರ ಮತ್ತು ಮೈಸೂರು ರೈತರಿಗಾಗಿ ನಿರ್ಮಿಸಲಾಗಿದೆ. ನಿಮ್ಮ ಫೋನ್‍ನಲ್ಲೇ ಕೆಲಸ ಮಾಡುತ್ತದೆ — ಪಾವತಿಸಿದ API ಇಲ್ಲ.',
      weed: 'ಕಳೆ',
      crop: 'ಬೆಳೆ',
      camNotSupported: 'ಈ ಬ್ರೌಸರ್‍ನಲ್ಲಿ ಕ್ಯಾಮೆರಾ ಬೆಂಬಲಿತವಲ್ಲ. ದಯವಿಟ್ಟು "ಫೋಟೋ ಅಪ್‍ಲೋಡ್" ಬಳಸಿ.',
      camPermission: 'ಕ್ಯಾಮೆರಾ ಅನುಮತಿ ನಿರಾಕರಿಸಲಾಗಿದೆ. ಬ್ರೌಸರ್ ಸೆಟ್ಟಿಂಗ್‍ಗಳಲ್ಲಿ ಅನುಮತಿ ನೀಡಿ, ಅಥವಾ "ಫೋಟೋ ಅಪ್‍ಲೋಡ್" ಬಳಸಿ.',
      camNotFound: 'ಈ ಸಾಧನದಲ್ಲಿ ಕ್ಯಾಮೆರಾ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು "ಫೋಟೋ ಅಪ್‍ಲೋಡ್" ಬಳಸಿ.',
      camHttps: 'ಕ್ಯಾಮೆರಾಗೆ ಸುರಕ್ಷಿತ ಸಂಪರ್ಕ (HTTPS) ಬೇಕು. GitHub Pages ಲಿಂಕ್ ತೆರೆಯಿರಿ, ಅಥವಾ "ಫೋಟೋ ಅಪ್‍ಲೋಡ್" ಬಳಸಿ.',
      camError: 'ಕ್ಯಾಮೆರಾ ತೆರೆಯಲಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು "ಫೋಟೋ ಅಪ್‍ಲೋಡ್" ಬಳಸಿ.',
      modelLoadError: 'AI ಮಾದರಿ ಲೋಡ್ ಆಗಲಿಲ್ಲ. ಸಂಪರ್ಕ ಪರಿಶೀಲಿಸಿ ಮತ್ತು ಪುಟವನ್ನು ಮರುಲೋಡ್ ಮಾಡಿ. ಸ್ಥಳೀಯವಾಗಿ ಚಾಲನೆ ಮಾಡುತ್ತಿದ್ದರೆ, ಸ್ಥಳೀಯ ವೆಬ್ ಸರ್ವರ್ ಬಳಸಿ (README ನೋಡಿ).',
      invalidImage: 'ಈ ಚಿತ್ರವನ್ನು ಓದಲಾಗಲಿಲ್ಲ. ಬೇರೆ ಫೋಟೋ ಪ್ರಯತ್ನಿಸಿ.',
      loadImageFirst: 'ದಯವಿಟ್ಟು ಮೊದಲು ಫೋಟೋ ತೆಗೆದುಕೊಳ್ಳಿ ಅಥವಾ ಅಪ್‍ಲೋಡ್ ಮಾಡಿ.',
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
    selectedSection: 1,
    locations: loadLocations(),
    ongoingLocations: [],
    liveWatchId: null,
    livePosition: null,
    pendingMapLocation: null,
    geoMap: null,
    liveMarker: null,
    liveCircle: null,
    markerLayer: null,
    pendingMarker: null,
    locationStatusKey: null,
    locationStatusKind: 'neutral',
    growthStage: localStorage.getItem(STORAGE_KEYS.growthStage) || 'unknown',
    intercropped: localStorage.getItem(STORAGE_KEYS.intercropped) === '1',
    drone: { running: false, paused: false, route: [], step: 0, visitedWeed: 0, totalWeed: 0, totalCells: 0, timer: null, speed: 2 }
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
  const themeToggle = $('themeToggle');
  const heroSlider = $('heroSlider');
  const sliderPrev = $('sliderPrev');
  const sliderNext = $('sliderNext');
  const heroDots = Array.from(document.querySelectorAll('.hero-dot'));
  const mockStats = $('mockStats');
  const geoMapEl = $('geoMap');
  const btnStartLocation = $('btnStartLocation');
  const btnStopLocation = $('btnStopLocation');
  const locationStatus = $('locationStatus');
  const locationAccuracy = $('locationAccuracy');
  const mapHint = $('mapHint');
  const supabaseUrlEl = $('supabaseUrl');
  const supabaseAnonKeyEl = $('supabaseAnonKey');
  const syncConsentEl = $('syncConsent');
  const btnSyncSupabase = $('btnSyncSupabase');
  const syncStatus = $('syncStatus');
  const growthStageEl = $('growthStage');
  const intercroppedEl = $('intercropped');
  const adviceContent = $('adviceContent');
  const droneCanvas = $('droneCanvas');
  const btnDroneStart = $('btnDroneStart');
  const btnDroneReset = $('btnDroneReset');
  const droneSpeedEl = $('droneSpeed');
  const droneSprayedEl = $('droneSprayed');
  const droneBlanketEl = $('droneBlanket');
  const droneSavedEl = $('droneSaved');
  const droneStatus = $('droneStatus');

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
    document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      el.placeholder = t(el.getAttribute('data-i18n-placeholder'));
    });
    document.querySelectorAll('[data-i18n-aria]').forEach(el => {
      el.setAttribute('aria-label', t(el.getAttribute('data-i18n-aria')));
    });
    document.querySelectorAll('[data-i18n-alt]').forEach(el => {
      el.alt = t(el.getAttribute('data-i18n-alt'));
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
  function loadLocations() {
    try {
      const items = JSON.parse(localStorage.getItem(STORAGE_KEYS.locations) || '[]');
      return Array.isArray(items) ? items.filter(isValidLocation) : [];
    } catch { return []; }
  }
  function saveLocations() {
    localStorage.setItem(STORAGE_KEYS.locations, JSON.stringify(state.locations.slice(0, 100)));
  }
  function isValidLocation(item) {
    return item && Number.isFinite(item.lat) && Number.isFinite(item.lng);
  }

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

  function normalize(s) { return String(s || '').trim().toLowerCase(); }

  function adviceMessageKey(weedCount, hasDetections) {
    if (!hasDetections) return 'adviceAskCloser';
    if (weedCount === 0) return 'adviceZero';
    if (weedCount <= 2) return 'adviceLow';
    if (weedCount <= 5) return 'adviceMed';
    return 'adviceHigh';
  }

  function renderAdvice() {
    if (!adviceContent) return;
    adviceContent.innerHTML = '';

    if (!state.lastInference || !state.rawOutput) {
      const p = document.createElement('p');
      p.className = 'muted small';
      p.textContent = t('adviceNoDetection');
      adviceContent.appendChild(p);
      return;
    }

    const hasDetections = state.currentDetections.length > 0;
    const weedCount = state.lastInference.weedCount || 0;
    const card = document.createElement('div');
    card.className = 'advice-card';
    const main = document.createElement('p');
    main.className = 'advice-main';
    main.textContent = t(adviceMessageKey(weedCount, hasDetections));
    card.appendChild(main);
    adviceContent.appendChild(card);

    if (!hasDetections) return;

    const stage = ['seedling', 'vegetative', 'flowering'].includes(state.growthStage)
      ? state.growthStage.charAt(0).toUpperCase() + state.growthStage.slice(1)
      : 'Unknown';
    const tips = [t('adviceStageTip' + stage)];
    if (state.intercropped) tips.push(t('adviceIntercropTip'));

    const tipsBox = document.createElement('div');
    tipsBox.className = 'advice-tips';
    const title = document.createElement('p');
    title.className = 'advice-tips-title';
    title.textContent = t('adviceTipsLabel');
    tipsBox.appendChild(title);
    const ul = document.createElement('ul');
    tips.forEach(text => {
      const li = document.createElement('li');
      li.textContent = text;
      ul.appendChild(li);
    });
    tipsBox.appendChild(ul);
    adviceContent.appendChild(tipsBox);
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
    loadImageFromSrc(dataUrl, 'camera-capture.jpg', 'camera').then(() => runDetection()).catch(err => showError(t('invalidImage')));
  }

  function handleFile(file) {
    if (!file) return;
    showError('');
    const reader = new FileReader();
    reader.onerror = () => showError(t('invalidImage'));
    reader.onload = (e) => {
      loadImageFromSrc(e.target.result, file.name, 'upload')
        .then(() => runDetection())
        .catch(() => showError(t('invalidImage')));
    };
    reader.readAsDataURL(file);
  }

  function loadImageFromSrc(src, name, source) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        state.currentImage = { src, name: name || 'photo.jpg', source: source || 'upload', width: img.naturalWidth, height: img.naturalHeight, element: img };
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

    const previousLocation = state.lastInference && state.currentImage && state.lastInference.imageSrc === state.currentImage.src
      ? state.lastInference.location : null;
    state.lastInference = {
      detections,
      weedCount,
      cropCount,
      avgConf,
      imageSrc: state.currentImage ? state.currentImage.src : null,
      name: state.currentImage ? state.currentImage.name : 'photo',
      source: state.currentImage ? state.currentImage.source : 'upload',
      location: previousLocation || null,
      ts: Date.now(),
      confThreshold: state.confThreshold
    };

    weedCountEl.textContent = String(weedCount);
    cropCountEl.textContent = String(cropCount);
    avgConfEl.textContent = avgConf == null ? '-' : Math.round(avgConf * 100) + '%';

    renderDetections(detections);
    drawBoxes(detections);
    updateVerdict(detections, weedCount, avgConf);
    attachLiveLocationToScan();
    attachPendingLocationToScan();
    updateMapHint();
    renderAdvice();
    btnSave.disabled = false;
    btnApplyToSection.disabled = false;
  }

  function isWeedLabel(label) {
    const n = normalize(label);
    if (!n) return false;
    if (n === 'crop' || n === 'crops') return false;
    if (n.includes('weed')) return true;
    // species-model support: anything not explicitly crop is treated as weed/species
    if (n === 'crop' || /^crop/.test(n)) return false;
    // if model has explicit Crop class only, others are weeds/species
    const classes = (state.modelMeta.classes || []).map(normalize);
    if (classes.includes('crop') && !classes.includes(n)) return true;
    return !isCropLabel(label);
  }
  function isCropLabel(label) {
    const n = normalize(label);
    if (!n) return false;
    if (n === 'crop' || n === 'crops') return true;
    // avoid classifying "cropweed" oddly; exact crop wins
    const classes = (state.modelMeta.classes || []).map(normalize);
    if (classes.includes('crop') && n === 'crop') return true;
    return /^crop/i.test(String(label || '').trim());
  }

  function setVerdict(kind, msg) {
    verdict.setAttribute('data-kind', kind);
    verdictText.textContent = msg;
  }

  function verdictKind(result) {
    if (!result) return 'none';
    if (result.weedCount > 0) return 'bad';
    if (result.avgConf != null && result.avgConf < 0.45) return 'warn';
    return 'good';
  }

  function verdictLabel(kind) {
    if (kind === 'bad') return t('markerWeeds');
    if (kind === 'warn') return t('markerUnsure');
    return t('markerNone');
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
        const labelName = isCropLabel(d.label) ? t('crop') : (normalize(d.label) === 'weed' ? t('weed') : d.label);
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
      const labelName = isCropLabel(d.label) ? t('crop') : (normalize(d.label) === 'weed' ? t('weed') : d.label);
      const text = labelName + ' ' + Math.round(d.conf * 100) + '%';
      ctx.font = '600 13px "Noto Sans", "Noto Sans Kannada", "Nirmala UI", "Kannada Sangam MN", sans-serif';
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
  function setLocationStatus(msg, kind, key) {
    locationStatus.textContent = msg;
    locationStatus.setAttribute('data-kind', kind || 'neutral');
    state.locationStatusKey = key || null;
    state.locationStatusKind = kind || 'neutral';
  }

  function setAccuracyText(position) {
    const accuracy = position && Number.isFinite(position.accuracy) ? Math.round(position.accuracy) : null;
    locationAccuracy.textContent = accuracy == null ? t('accuracyNone') : t('accuracyMetres', { n: accuracy });
  }

  function updateLocationControls() {
    const watching = state.liveWatchId != null;
    btnStartLocation.disabled = watching;
    btnStopLocation.disabled = !watching;
  }

  function updateMapHint() {
    const waiting = state.lastInference && state.lastInference.source === 'upload' && !state.lastInference.location;
    mapHint.textContent = waiting ? t('mapLocationWaiting') : t('mapHint');
  }

  function initGeoMap() {
    if (typeof L === 'undefined' || !geoMapEl) {
      setLocationStatus(t('mapUnavailable'), 'bad', 'mapUnavailable');
      btnStartLocation.disabled = true;
      btnStopLocation.disabled = true;
      return;
    }
    state.geoMap = L.map(geoMapEl, { prefersCanvas: true }).setView([12.5, 76.6], 8);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(state.geoMap);
    state.markerLayer = L.layerGroup().addTo(state.geoMap);
    state.geoMap.on('click', handleMapClick);
    renderGeoMarkers();
    updateLocationControls();
    if (!navigator.onLine) setLocationStatus(t('locationOffline'), 'warn', 'locationOffline');
  }

  function createScanIcon(kind, pending) {
    const cls = pending ? 'scan-marker-pending' : (kind === 'bad' ? 'scan-marker-weeds' : (kind === 'warn' ? 'scan-marker-unsure' : 'scan-marker-none'));
    return L.divIcon({ className: 'scan-marker ' + cls, iconSize: [16, 16], iconAnchor: [8, 8] });
  }

  function locationRecordFromScan(scan, source) {
    if (!scan || !scan.location || !Number.isFinite(scan.location.lat) || !Number.isFinite(scan.location.lng)) return null;
    return {
      id: scan.location.id || ('loc_' + uid()),
      scanId: scan.id || ('scan_' + uid()),
      ts: scan.ts || Date.now(),
      lat: scan.location.lat,
      lng: scan.location.lng,
      accuracy: scan.location.accuracy,
      section: state.selectedSection,
      weedCount: scan.weedCount,
      cropCount: scan.cropCount,
      verdict: verdictKind(scan),
      source: source || scan.source || 'camera',
      synced: Boolean(scan.location.synced)
    };
  }

  function saveLocationRecord(record) {
    if (!record) return;
    const idx = state.locations.findIndex(item => item.id === record.id);
    if (idx >= 0) state.locations[idx] = record;
    else state.locations.unshift(record);
    state.locations = state.locations.slice(0, 100);
    saveLocations();
    addScanMarker(record);
  }

  function popupHtml(record) {
    const kind = record.verdict || (record.weedCount > 0 ? 'bad' : 'good');
    return '<div class="scan-popup-title">' + escapeHtml(t('markerPopupTitle')) + '</div>' +
      '<p>' + escapeHtml(t('markerDate')) + ': ' + escapeHtml(nowLabel(record.ts)) + '</p>' +
      '<p>' + escapeHtml(t('section')) + ': ' + escapeHtml(String(record.section == null ? '-' : record.section)) + '</p>' +
      '<p>' + escapeHtml(t('markerWeedsLabel')) + ': ' + escapeHtml(String(record.weedCount == null ? '-' : record.weedCount)) + '</p>' +
      '<p>' + escapeHtml(t('markerCropsLabel')) + ': ' + escapeHtml(String(record.cropCount == null ? '-' : record.cropCount)) + '</p>' +
      '<p>' + escapeHtml(t('markerVerdict')) + ': ' + escapeHtml(verdictLabel(kind)) + '</p>';
  }

  function addScanMarker(record) {
    if (!state.markerLayer || !isValidLocation(record)) return;
    const existing = state.ongoingLocations.find(item => item.marker && item.id === record.id);
    if (existing) existing.marker.remove();
    const marker = L.marker([record.lat, record.lng], { icon: createScanIcon(record.verdict, false) })
      .bindPopup(popupHtml(record));
    marker.addTo(state.markerLayer);
    state.ongoingLocations = state.ongoingLocations.filter(item => item.id !== record.id);
    state.ongoingLocations.push({ id: record.id, marker });
  }

  function renderGeoMarkers() {
    if (!state.markerLayer) return;
    state.markerLayer.clearLayers();
    state.ongoingLocations = [];
    state.locations.filter(isValidLocation).forEach(addScanMarker);
    if (state.pendingMapLocation && state.geoMap) {
      const marker = L.marker([state.pendingMapLocation.lat, state.pendingMapLocation.lng], { icon: createScanIcon('pending', true) })
        .addTo(state.markerLayer)
        .bindPopup(t('markerPending'));
      state.pendingMarker = marker;
    }
  }

  function removePendingMarker() {
    if (state.pendingMarker) state.pendingMarker.remove();
    state.pendingMarker = null;
  }

  function attachLiveLocationToScan() {
    const scan = state.lastInference;
    if (!scan || scan.source !== 'camera' || scan.location || !state.livePosition) return;
    const record = locationRecordFromScan({ ...scan, location: { ...state.livePosition, id: 'loc_' + uid() } }, 'camera');
    scan.location = { ...record };
    saveLocationRecord(record);
    updateMapHint();
  }

  function attachPendingLocationToScan() {
    const scan = state.lastInference;
    if (!scan || scan.location || !state.pendingMapLocation) return;
    const record = locationRecordFromScan({ ...scan, location: { ...state.pendingMapLocation, id: 'loc_' + uid() } }, 'map');
    scan.location = { ...record };
    saveLocationRecord(record);
    state.pendingMapLocation = null;
    removePendingMarker();
    setLocationStatus(t('mapLocationSet'), 'good', 'mapLocationSet');
    updateMapHint();
  }

  function handleMapClick(event) {
    state.pendingMapLocation = { lat: event.latlng.lat, lng: event.latlng.lng, accuracy: null };
    removePendingMarker();
    if (state.pendingMarker) state.pendingMarker.remove();
    state.pendingMarker = L.marker([state.pendingMapLocation.lat, state.pendingMapLocation.lng], { icon: createScanIcon('pending', true) })
      .addTo(state.markerLayer)
      .bindPopup(t('markerPending'))
      .openPopup();
    const attached = Boolean(state.lastInference && !state.lastInference.location);
    attachPendingLocationToScan();
    if (!attached) setLocationStatus(t('mapLocationSet'), 'good', 'mapLocationSet');
  }

  function updateLivePosition(position) {
    const coords = position && position.coords;
    if (!coords || !Number.isFinite(coords.latitude) || !Number.isFinite(coords.longitude)) return;
    const accuracy = Number.isFinite(coords.accuracy) ? Math.max(0, coords.accuracy) : null;
    state.livePosition = { lat: coords.latitude, lng: coords.longitude, accuracy };
    setLocationStatus(t('locationWatching'), 'good', 'locationWatching');
    setAccuracyText(state.livePosition);
    if (state.geoMap && typeof L !== 'undefined') {
      if (state.liveCircle) state.liveCircle.setLatLng([state.livePosition.lat, state.livePosition.lng]).setRadius(accuracy || 1);
      else state.liveCircle = L.circle([state.livePosition.lat, state.livePosition.lng], {
        radius: accuracy || 1,
        color: '#3567b7',
        fillColor: '#8ab4f8',
        fillOpacity: 0.18,
        weight: 1
      }).addTo(state.geoMap);
      if (state.liveMarker) state.liveMarker.setLatLng([state.livePosition.lat, state.livePosition.lng]);
      else state.liveMarker = L.circleMarker([state.livePosition.lat, state.livePosition.lng], {
        radius: 7,
        color: '#fff',
        weight: 2,
        fillColor: '#3567b7',
        fillOpacity: 1
      }).addTo(state.geoMap);
      state.geoMap.setView([state.livePosition.lat, state.livePosition.lng], Math.max(state.geoMap.getZoom(), 13));
    }
    attachLiveLocationToScan();
  }

  function handleLocationError(error) {
    const name = error && error.name;
    if (name === 'PERMISSION_DENIED') {
      stopLiveLocation();
      setLocationStatus(t('locationDenied'), 'bad', 'locationDenied');
    } else if (name === 'POSITION_UNAVAILABLE') {
      setLocationStatus(t('locationUnavailable'), 'warn', 'locationUnavailable');
    } else if (name === 'TIMEOUT') {
      setLocationStatus(t('locationTimeout'), 'warn', 'locationTimeout');
    } else {
      setLocationStatus(t('locationUnavailable'), 'warn', 'locationUnavailable');
    }
    setAccuracyText(null);
  }

  function startLiveLocation() {
    if (!navigator.geolocation) {
      setLocationStatus(t('locationUnsupported'), 'bad', 'locationUnsupported');
      return;
    }
    if (state.liveWatchId != null) return;
    setLocationStatus(t('locationStarting'), 'warn', 'locationStarting');
    state.liveWatchId = navigator.geolocation.watchPosition(updateLivePosition, handleLocationError, {
      enableHighAccuracy: true,
      maximumAge: 0,
      timeout: 15000
    });
    updateLocationControls();
  }

  function stopLiveLocation() {
    if (state.liveWatchId != null) {
      navigator.geolocation.clearWatch(state.liveWatchId);
      state.liveWatchId = null;
    }
    state.livePosition = null;
    if (state.liveMarker) { state.liveMarker.remove(); state.liveMarker = null; }
    if (state.liveCircle) { state.liveCircle.remove(); state.liveCircle = null; }
    setAccuracyText(null);
    updateLocationControls();
    setLocationStatus(t('locationStopped'), 'neutral', 'locationStopped');
  }

  function supabaseConfig() {
    return {
      url: (supabaseUrlEl.value || '').trim().replace(/\/+$/, ''),
      key: (supabaseAnonKeyEl.value || '').trim()
    };
  }

  function updateSyncControls() {
    const config = supabaseConfig();
    const connected = /^https:\/\/[^\s]+\.supabase\.co$/i.test(config.url) && config.key.length > 20 && !/service_role|secret/i.test(config.key);
    btnSyncSupabase.disabled = !connected || !syncConsentEl.checked;
    if (!connected) setSyncStatus(t('syncNeedConfig'));
    else if (!syncConsentEl.checked) setSyncStatus(t('syncNeedConsent'));
    else setSyncStatus(t('syncIdle'));
  }

  function setSyncStatus(msg) {
    syncStatus.textContent = msg;
  }

  function persistSupabaseUi() {
    const config = supabaseConfig();
    localStorage.setItem(STORAGE_KEYS.supabaseUrl, config.url);
    localStorage.setItem(STORAGE_KEYS.supabaseAnonKey, config.key);
    localStorage.setItem(STORAGE_KEYS.syncConsent, syncConsentEl.checked ? '1' : '0');
    updateSyncControls();
  }

  function initSupabaseUi() {
    supabaseUrlEl.value = localStorage.getItem(STORAGE_KEYS.supabaseUrl) || '';
    supabaseAnonKeyEl.value = localStorage.getItem(STORAGE_KEYS.supabaseAnonKey) || '';
    syncConsentEl.checked = localStorage.getItem(STORAGE_KEYS.syncConsent) === '1';
    updateSyncControls();
  }

  async function anonymousSession(config) {
    const res = await fetch(config.url + '/auth/v1/signup', {
      method: 'POST',
      headers: { 'apikey': config.key, 'Content-Type': 'application/json' },
      body: JSON.stringify({ data: { app: 'smart-ai-weed-detector' } })
    });
    if (!res.ok) throw new Error('auth ' + res.status);
    const data = await res.json();
    const token = data.access_token || (data.session && data.session.access_token);
    const user = data.user || (data.session && data.session.user);
    if (!token || !user || !user.id) throw new Error('no anonymous session');
    return { token, userId: user.id };
  }

  async function syncLocationsToSupabase() {
    const config = supabaseConfig();
    if (!syncConsentEl.checked) { setSyncStatus(t('syncNeedConsent')); return; }
    if (!/^https:\/\/[^\s]+\.supabase\.co$/i.test(config.url) || config.key.length < 20 || /service_role|secret/i.test(config.key)) {
      setSyncStatus(t('syncNeedConfig'));
      return;
    }
    if (!state.locations.length) { setSyncStatus(t('syncNoLocations')); return; }
    btnSyncSupabase.disabled = true;
    setSyncStatus(t('syncing'));
    try {
      const session = await anonymousSession(config);
      const rows = state.locations.map(item => ({
        id: item.id,
        user_id: session.userId,
        created_at: new Date(item.ts || Date.now()).toISOString(),
        lat: item.lat,
        lng: item.lng,
        accuracy_m: Number.isFinite(item.accuracy) ? Math.round(item.accuracy) : null,
        section: item.section,
        weed_count: item.weedCount,
        crop_count: item.cropCount,
        verdict: item.verdict || (item.weedCount > 0 ? 'weeds' : 'none'),
        source: item.source || 'camera'
      }));
      const res = await fetch(config.url + '/rest/v1/weed_scans', {
        method: 'POST',
        headers: {
          'apikey': config.key,
          'Authorization': 'Bearer ' + session.token,
          'Content-Type': 'application/json',
          'Prefer': 'resolution=merge-duplicates,return=minimal'
        },
        body: JSON.stringify(rows)
      });
      if (!res.ok) throw new Error('sync ' + res.status);
      state.locations.forEach(item => { item.synced = true; });
      saveLocations();
      setSyncStatus(t('syncDone', { n: rows.length }));
    } catch (err) {
      console.error(err);
      setSyncStatus(t('syncFailed'));
    } finally {
      updateSyncControls();
    }
  }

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
    resetDroneSim(true);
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
    resetDroneSim(true);
  }

  function clearMap() {
    state.map = makeMap(state.map.rows, state.map.cols);
    state.selectedSection = 1;
    saveMap();
    renderMap();
    resetDroneSim(true);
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
      source: state.lastInference.source || 'upload',
      location: state.lastInference.location || null,
      section: state.selectedSection,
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
    if (!window.confirm(t('deleteHistoryConfirm'))) return;
    state.history = [];
    state.locations = [];
    state.ongoingLocations.forEach(item => { if (item.marker) item.marker.remove(); });
    state.ongoingLocations = [];
    if (state.markerLayer) state.markerLayer.clearLayers();
    if (state.lastInference) state.lastInference.location = null;
    state.pendingMapLocation = null;
    removePendingMarker();
    saveHistory();
    saveLocations();
    renderHistory();
    updateMapHint();
    setSyncStatus(t('syncIdle'));
  }
  // -------------------- Advice UI --------------------
  function initAdviceUi() {
    if (growthStageEl) growthStageEl.value = state.growthStage || 'unknown';
    if (intercroppedEl) intercroppedEl.checked = !!state.intercropped;
  }

  // -------------------- Drone simulation --------------------
  function getDroneCells() {
    const rows = state.map.rows;
    const cols = state.map.cols;
    const cells = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const cell = state.map.cells[idx];
        const weed = !!(cell && cell.weedCount > 0);
        cells.push({ r, c, weed, id: cell ? cell.id : idx + 1, weedCount: cell ? cell.weedCount : null });
      }
    }
    return { rows, cols, cells };
  }

  function buildLawnMowerRoute(rows, cols) {
    const route = [];
    for (let r = 0; r < rows; r++) {
      if (r % 2 === 0) {
        for (let c = 0; c < cols; c++) route.push({ r, c });
      } else {
        for (let c = cols - 1; c >= 0; c--) route.push({ r, c });
      }
    }
    return route;
  }

  function resetDroneSim(keepStatus) {
    if (state.drone.timer) { clearTimeout(state.drone.timer); state.drone.timer = null; }
    const grid = getDroneCells();
    state.drone.running = false;
    state.drone.paused = false;
    state.drone.route = buildLawnMowerRoute(grid.rows, grid.cols);
    state.drone.step = 0;
    state.drone.visitedWeed = 0;
    state.drone.totalWeed = grid.cells.filter(c => c.weed).length;
    state.drone.totalCells = grid.cells.length;
    state.drone.visited = new Set();
    if (btnDroneStart) btnDroneStart.querySelector('span').textContent = t('droneStart');
    updateDroneStats();
    drawDrone();
    if (droneStatus && !keepStatus) {
      droneStatus.textContent = state.drone.totalWeed > 0 ? t('droneDisclaimer') : t('droneNoMap');
    } else if (droneStatus && keepStatus) {
      droneStatus.textContent = state.drone.totalWeed > 0 ? t('droneDisclaimer') : t('droneNoMap');
    }
  }

  function updateDroneStats() {
    const sprayed = state.drone.visitedWeed;
    const total = state.drone.totalCells || 0;
    const blanket = total;
    const saved = blanket > 0 ? Math.max(0, Math.round(((blanket - sprayed) / blanket) * 100)) : 0;
    if (droneSprayedEl) droneSprayedEl.textContent = sprayed + ' / ' + state.drone.totalWeed;
    if (droneBlanketEl) droneBlanketEl.textContent = String(blanket);
    if (droneSavedEl) droneSavedEl.textContent = saved + '%';
  }

  function drawDrone() {
    if (!droneCanvas) return;
    const ctx = droneCanvas.getContext('2d');
    const W = droneCanvas.width;
    const H = droneCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#e7efe0';
    ctx.fillRect(0, 0, W, H);

    const grid = getDroneCells();
    const rows = grid.rows;
    const cols = grid.cols;
    const pad = 24;
    const cellW = (W - pad * 2) / cols;
    const cellH = (H - pad * 2) / rows;

    // grid cells
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const cell = grid.cells[idx];
        const x = pad + c * cellW;
        const y = pad + r * cellH;
        const key = r + ',' + c;
        const visited = state.drone.visited && state.drone.visited.has(key);
        let fill = '#f6f1e8';
        if (cell.weed) fill = '#f4cfc4';
        else if (cell.weedCount === 0) fill = '#dceddf';
        if (visited && cell.weed) fill = '#b7d7a8';
        if (visited && !cell.weed) fill = '#eef3ea';
        ctx.fillStyle = fill;
        ctx.fillRect(x + 2, y + 2, cellW - 4, cellH - 4);
        ctx.strokeStyle = 'rgba(90,74,58,0.25)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 2, y + 2, cellW - 4, cellH - 4);

        // label
        ctx.fillStyle = '#5a4a3a';
        ctx.font = '12px "Noto Sans", "Noto Sans Kannada", "Nirmala UI", "Kannada Sangam MN", sans-serif';
        ctx.fillText(String(cell.id), x + 8, y + 16);
        if (cell.weed) {
          ctx.fillStyle = '#a8421d';
          ctx.font = 'bold 12px "Noto Sans", "Noto Sans Kannada", "Nirmala UI", "Kannada Sangam MN", sans-serif';
          ctx.fillText('WEED', x + 8, y + cellH - 10);
        }
      }
    }

    // route line
    if (state.drone.route && state.drone.route.length) {
      ctx.strokeStyle = 'rgba(53,103,183,0.35)';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      state.drone.route.forEach((p, i) => {
        const x = pad + p.c * cellW + cellW / 2;
        const y = pad + p.r * cellH + cellH / 2;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // drone
    const pos = state.drone.route[Math.min(state.drone.step, state.drone.route.length - 1)] || { r: 0, c: 0 };
    const dx = pad + pos.c * cellW + cellW / 2;
    const dy = pad + pos.r * cellH + cellH / 2;
    // spray effect
    const key = pos.r + ',' + pos.c;
    const curCell = grid.cells[pos.r * cols + pos.c];
    if (state.drone.running && curCell && curCell.weed) {
      ctx.fillStyle = 'rgba(126, 200, 80, 0.25)';
      ctx.beginPath(); ctx.arc(dx, dy, Math.min(cellW, cellH) * 0.35, 0, Math.PI * 2); ctx.fill();
    }
    // drone body
    ctx.fillStyle = '#2f5ea6';
    ctx.beginPath(); ctx.arc(dx, dy, 12, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
    ctx.strokeStyle = '#2f5ea6'; ctx.lineWidth = 2;
    [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([sx,sy]) => {
      ctx.beginPath(); ctx.moveTo(dx, dy); ctx.lineTo(dx + sx*20, dy + sy*20); ctx.stroke();
      ctx.fillStyle = '#8ab4f8'; ctx.beginPath(); ctx.arc(dx + sx*20, dy + sy*20, 4, 0, Math.PI*2); ctx.fill();
    });
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 10px sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('D', dx, dy);
    ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
  }

  function stepDrone() {
    if (!state.drone.running) return;
    const grid = getDroneCells();
    const route = state.drone.route;
    if (state.drone.step >= route.length) {
      finishDrone();
      return;
    }
    const pos = route[state.drone.step];
    const key = pos.r + ',' + pos.c;
    if (!state.drone.visited.has(key)) {
      state.drone.visited.add(key);
      const cell = grid.cells[pos.r * grid.cols + pos.c];
      if (cell && cell.weed) state.drone.visitedWeed += 1;
    }
    updateDroneStats();
    drawDrone();
    state.drone.step += 1;
    if (state.drone.step >= route.length) {
      finishDrone();
      return;
    }
    const delay = Math.max(120, 700 - (state.drone.speed - 1) * 140);
    state.drone.timer = setTimeout(stepDrone, delay);
  }

  function finishDrone() {
    state.drone.running = false;
    if (state.drone.timer) { clearTimeout(state.drone.timer); state.drone.timer = null; }
    if (btnDroneStart) btnDroneStart.querySelector('span').textContent = t('droneStart');
    if (droneStatus) droneStatus.textContent = t('droneComplete') + ' ' + t('droneDisclaimer');
    drawDrone();
  }

  function toggleDroneSim() {
    if (state.drone.running) {
      // pause
      state.drone.running = false;
      if (state.drone.timer) { clearTimeout(state.drone.timer); state.drone.timer = null; }
      if (btnDroneStart) btnDroneStart.querySelector('span').textContent = t('droneStart');
      if (droneStatus) droneStatus.textContent = t('droneDisclaimer');
      return;
    }
    // start or resume
    if (state.drone.step >= state.drone.route.length) {
      resetDroneSim(true);
    }
    state.drone.running = true;
    if (btnDroneStart) btnDroneStart.querySelector('span').textContent = t('dronePause');
    if (droneStatus) droneStatus.textContent = t('droneDisclaimer');
    stepDrone();
  }

  // -------------------- Actions --------------------
  function resetScan() {
    stopCamera();
    state.currentImage = null;
    state.currentDetections = [];
    state.rawOutput = null;
    state.lastInference = null;
    state.pendingMapLocation = null;
    removePendingMarker();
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
    updateMapHint();
    renderAdvice();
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
    renderGeoMarkers();
    updateMapHint();
    updateSyncControls();
    drawDrone();
    if (btnDroneStart) btnDroneStart.querySelector('span').textContent = t(state.drone.running ? 'dronePause' : 'droneStart');
    if (droneStatus) droneStatus.textContent = state.drone.totalWeed > 0 ? t('droneDisclaimer') : t('droneNoMap');
    if (state.locationStatusKey) setLocationStatus(t(state.locationStatusKey), state.locationStatusKind, state.locationStatusKey);
    if (state.lastInference) {
      renderDetections(state.currentDetections);
      drawBoxes(state.currentDetections);
      updateVerdict(state.currentDetections, state.lastInference.weedCount, state.lastInference.avgConf);
      renderAdvice();
    } else {
      setVerdict('neutral', t('verdictIdle'));
      renderDetections([]);
      renderAdvice();
    }
    // keep model status text in sync
    if (state.session) setModelStatus('ready', t('modelReady'));
    else if (modelStatus.getAttribute('data-state') === 'error') setModelStatus('error', t('modelError'));
    else setModelStatus('loading', t('modelLoading'));
  }

  function currentTheme() {
    return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
  }

  function applyTheme(theme, remember) {
    document.documentElement.dataset.theme = theme;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = theme === 'dark' ? '#101713' : '#1f6a3a';
    if (remember) {
      try { localStorage.setItem(STORAGE_KEYS.theme, theme); } catch (e) {}
    }
    if (themeToggle) themeToggle.setAttribute('data-i18n-aria', theme === 'dark' ? 'themeToLight' : 'themeToDark');
    applyI18n();
  }

  function initTheme() {
    applyTheme(currentTheme(), false);
    const mq = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)');
    if (mq && mq.addEventListener) {
      mq.addEventListener('change', (e) => {
        try { if (localStorage.getItem(STORAGE_KEYS.theme)) return; } catch (err) {}
        applyTheme(e.matches ? 'dark' : 'light', false);
      });
    }
    if (themeToggle) {
      themeToggle.addEventListener('click', () => {
        applyTheme(currentTheme() === 'dark' ? 'light' : 'dark', true);
      });
    }
  }

  function initHeroSlider() {
    if (!heroSlider) return;
    const slideWidth = () => Math.max(1, Math.round(heroSlider.clientWidth));
    const lastIndex = Math.max(0, heroSlider.querySelectorAll('.hero-slide').length - 1);
    let active = 0;

    function updateActive() {
      const i = Math.min(lastIndex, Math.max(0, Math.round(heroSlider.scrollLeft / slideWidth())));
      active = i;
      heroDots.forEach((dot, idx) => dot.setAttribute('aria-current', idx === i ? 'true' : 'false'));
      if (sliderPrev) sliderPrev.disabled = i === 0;
      if (sliderNext) sliderNext.disabled = i === lastIndex;
      if (mockStats) mockStats.hidden = i !== 0;
    }

    function goTo(i) {
      const target = Math.min(lastIndex, Math.max(0, i));
      heroSlider.scrollTo({ left: target * slideWidth(), behavior: 'smooth' });
    }

    let ticking = false;
    heroSlider.addEventListener('scroll', () => {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(() => { ticking = false; updateActive(); });
    }, { passive: true });
    window.addEventListener('resize', () => { heroSlider.scrollLeft = active * slideWidth(); updateActive(); });
    if (sliderPrev) sliderPrev.addEventListener('click', () => goTo(active - 1));
    if (sliderNext) sliderNext.addEventListener('click', () => goTo(active + 1));
    heroDots.forEach((dot, idx) => dot.addEventListener('click', () => goTo(idx)));
    heroSlider.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight') { e.preventDefault(); goTo(active + 1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); goTo(active - 1); }
    });

    let startX = 0;
    let startScroll = 0;
    let dragging = false;
    heroSlider.addEventListener('pointerdown', (e) => {
      if (e.pointerType !== 'mouse' || e.button !== 0) return;
      dragging = true;
      startX = e.clientX;
      startScroll = heroSlider.scrollLeft;
      heroSlider.classList.add('dragging');
      heroSlider.setPointerCapture(e.pointerId);
    });
    heroSlider.addEventListener('pointermove', (e) => {
      if (dragging) heroSlider.scrollLeft = startScroll - (e.clientX - startX);
    });
    function endDrag(e) {
      if (!dragging) return;
      dragging = false;
      heroSlider.classList.remove('dragging');
      goTo(Math.round(heroSlider.scrollLeft / slideWidth()));
      if (e && heroSlider.hasPointerCapture && heroSlider.hasPointerCapture(e.pointerId)) {
        heroSlider.releasePointerCapture(e.pointerId);
      }
    }
    heroSlider.addEventListener('pointerup', endDrag);
    heroSlider.addEventListener('pointercancel', endDrag);
    updateActive();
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
    btnStartLocation.addEventListener('click', startLiveLocation);
    btnStopLocation.addEventListener('click', stopLiveLocation);
    btnSyncSupabase.addEventListener('click', syncLocationsToSupabase);
    supabaseUrlEl.addEventListener('input', persistSupabaseUi);
    supabaseAnonKeyEl.addEventListener('input', persistSupabaseUi);
    syncConsentEl.addEventListener('change', persistSupabaseUi);
    window.addEventListener('offline', () => {
      if (!state.livePosition) setLocationStatus(t('locationOffline'), 'warn', 'locationOffline');
    });
    window.addEventListener('online', () => {
      if (state.locationStatusKey === 'locationOffline' && state.liveWatchId == null) {
        setLocationStatus(t('locationIdle'), 'neutral', 'locationIdle');
      }
    });
    confSlider.addEventListener('input', onConfChange);
    mapRows.addEventListener('change', rebuildMap);
    mapCols.addEventListener('change', rebuildMap);
    if (growthStageEl) growthStageEl.addEventListener('change', () => { state.growthStage = growthStageEl.value; localStorage.setItem(STORAGE_KEYS.growthStage, state.growthStage); renderAdvice(); });
    if (intercroppedEl) intercroppedEl.addEventListener('change', () => { state.intercropped = intercroppedEl.checked; localStorage.setItem(STORAGE_KEYS.intercropped, state.intercropped ? '1' : '0'); renderAdvice(); });
    if (btnDroneStart) btnDroneStart.addEventListener('click', toggleDroneSim);
    if (btnDroneReset) btnDroneReset.addEventListener('click', resetDroneSim);
    if (droneSpeedEl) droneSpeedEl.addEventListener('input', () => { state.drone.speed = parseInt(droneSpeedEl.value, 10) || 2; });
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
    initTheme();
    applyI18n();
    initHeroSlider();
    syncConfUi();
    bindEvents();
    initAdviceUi();
    renderMap();
    renderHistory();
    renderDetections([]);
    setLocationStatus(t('locationIdle'), 'neutral', 'locationIdle');
    initGeoMap();
    initSupabaseUi();
    updateMapHint();
    setVerdict('neutral', t('verdictIdle'));
    renderAdvice();
    resetDroneSim();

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
