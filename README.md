# FaceSwap Video Pro (ONNX AI + Video)

مشروع Android Studio متكامل بلغة **Kotlin** لتبديل الوجوه في الفيديوهات باستخدام **ONNX Runtime** و**Google ML Kit**.

## تفعيل الذكاء الاصطناعي الكامل (خطوة واحدة قبل البناء)
أنشئ مجلد `app/src/main/assets/` وضع بداخله هذين الملفين:
1. `w600k_r50.onnx` (نموذج ArcFace من حزمة InsightFace `buffalo_l` لاستخراج بصمة الوجه 512-d).
2. `inswapper_128.onnx` (نموذج التبديل العصبي 128×128).

بمجرد وجود الملفين في `app/src/main/assets/`، سيعمل التطبيق تلقائياً بمحرك **ONNX AI** الكامل دون أي تعديل إضافي في الكود (وفي حال عدم وجودهما يعمل بالمحرك السريع البديل).

## بناء ملف الـ APK
- **عبر GitHub Actions:** ارفع المشروع على GitHub ثم افتح تبويب **Actions** وشغّل **Build Android APK**.
- **عبر Android Studio:** افتح مجلد `FaceSwapVideoPro` واختر **Build > Build APK(s)**.
