# المحرك
التشغيل الكامل: `python run_engine.py`
أو على مراحل: `python run_engine.py walk` ثم `jump` ثم `flight` ثم `test`.
النتائج في out_engine/. المكتبات: NumPy و Pillow و OpenCV (ffmpeg اختياري).

- motions/walk.json و jump.json و flight.json: الحركات.
- motions/sockets.json: السوكيتات وطبقاتها.
- engine/solve.py: الوضع ثلاثي الأبعاد إلى زاوية وتحجيم، والانتقال بين حركتين.
- tests/side_golden.json: بصمة الجانبي. tests/walk_approved.json: المشي المعتمد.

- engine/head.py و head_art.py: طبقات الرأس في engine/assets/head/ ومعاها manifest.json. تبديل طبقة = تبديل الـ PNG وتعديل pivot_px.
- مراحل إضافية: `python run_engine.py head` و `talk`. لصوت حقيقي: `TALK_WAV=voice.wav python run_engine.py talk`
