"""Line-of-business detection when the caller sends none (decision 2026-12-03).

The chain, in order (``decide.decide_lob``): the caller's line -> the text
detector over the MinerU page text (``text_detector``) -> the model detector
(``model_detector``) -> the fallback (``_fallback.json``, flagged, held for
review). Each detector reads page by page until it is sure, and every decision
carries its evidence. The shared shapes are in :mod:`serving.lob_detection.types`.
Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md.
"""
