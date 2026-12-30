"""UI text for the three restoration algorithms."""
ALGORITHM_LABELS = {
    '平滑底色与渐变，自动分析色块边缘': ('Smooth tones and gradients · Automatic edge analysis', 'ベタとグラデーションを補正 · 境界を自動判定'),
    '匹配网点周期与相位，自动分析色块边缘': ('Match dot spacing and phase · Automatic edge analysis', '網点の周期と位相を照合 · 境界を自動判定'),
    '自动适配单色印刷与全彩页面': ('Adapt to tinted and full-color pages', '単色刷りとフルカラーに自動対応'),
    '在顶部选择平涂、网点或彩色。右侧可为单个框指定算法，边缘自动判断。': ('Choose Flat, Halftone or Color above. Override individual boxes on the right. Edges are detected automatically.', '上部でベタ、網点、カラーを選択します。右側で枠ごとに変更できます。境界は自動判定されます。'),
    '对比': ('Compare', '比較'),
    '左侧显示原图，右侧显示修复结果。缩放和移动同步。': ('Original on the left, result on the right. Pan and zoom together.', '左に原画、右に補正結果を表示します。移動と拡大は連動します。'),
    '本框已固定使用 {0}，更改整本默认值不会影响此框。': ('This box will keep using {0} when the book default changes.', 'この枠は作品の既定値を変更しても {0} に固定されます。'),
    '本页载入 {0} 个框，翻页将沿用旧批次标注。可更换算法后另存。': ('Loaded {0} boxes. Other pages will use the saved batch annotations. Choose an algorithm and export a new copy.', '{0} 個の枠を読み込みました。他のページも旧バッチの注釈を使います。補正方式を変更して別に保存できます。'),
    '网点 · 双向同相位': ('Halftone · Phase edges', '網点 · 同位相の境界補正'),
    '底色 {0} px · 白底 {1} px': ('Tones {0} px · Paper {1} px', '地色 {0} px · 白地 {1} px'),
    '跟随整本（{0}）': ('Follow book ({0})', '作品に従う（{0}）'),
}
