# -*- coding: utf-8 -*-
"""Generate Draw.io block diagrams for Huong 3 modules (RLH, BandSACM, SPF-B2)."""
import os
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape


class DrawioBuilder:
    def __init__(self, diagram_id, name, width, height):
        self.diagram_id = diagram_id
        self.name = name
        self.width = width
        self.height = height
        self.cells = []
        self._ids = {"0", "1"}

    def _check_id(self, cid):
        if cid in self._ids:
            raise ValueError(f"Duplicate cell id: {cid}")
        self._ids.add(cid)

    def vertex(self, cid, x, y, w, h, value, style, parent="1"):
        self._check_id(cid)
        self.cells.append(
            f'        <mxCell id="{cid}" parent="{parent}" style="{style}" '
            f'value="{escape(value, {chr(34): "&quot;"})}" vertex="1">\n'
            f'          <mxGeometry height="{h}" width="{w}" x="{x}" y="{y}" as="geometry" />\n'
            f'        </mxCell>'
        )

    def edge(self, cid, src, dst, style, value="", points=None, label_pos=None, parent="1"):
        self._check_id(cid)
        val_attr = f' value="{escape(value, {chr(34): "&quot;"})}"' if value else ""
        geom_attrs = 'relative="1"'
        if label_pos is not None:
            geom_attrs += f' x="{label_pos[0]}" y="{label_pos[1]}"'
        inner = []
        if label_pos is not None:
            inner.append('            <mxPoint as="offset" />')
        if points:
            pts = "\n".join(f'              <mxPoint x="{px}" y="{py}" />' for px, py in points)
            inner.append(f'            <Array as="points">\n{pts}\n            </Array>')
        if inner:
            inner_xml = "\n" + "\n".join(inner) + "\n          "
            geom = f'          <mxGeometry {geom_attrs} as="geometry">{inner_xml}</mxGeometry>'
        else:
            geom = f'          <mxGeometry {geom_attrs} as="geometry" />'
        self.cells.append(
            f'        <mxCell id="{cid}" edge="1" parent="{parent}" source="{src}" style="{style}" target="{dst}"{val_attr}>\n'
            f'{geom}\n'
            f'        </mxCell>'
        )

    def add_legend(self, x, y, w, items):
        self.vertex(
            "legend_box", x, y, w, 52, "",
            "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=4 4;fillColor=#ffffff;strokeColor=#9ca3af;",
        )
        self.vertex(
            "leg_title", x + 14, y + 13, 68, 26,
            "<b><i>Chú thích:</i></b>",
            "text;html=1;align=left;verticalAlign=middle;strokeColor=none;fillColor=none;fontSize=11;",
        )
        cx = x + 90
        for idx, item in enumerate(items):
            kind = item[0]
            if kind == "box":
                _, style, label, lw = item
                self.vertex(f"leg_b_{idx}", cx, y + 14, 40, 24, "", style)
                self.vertex(
                    f"leg_t_{idx}", cx + 46, y + 13, lw, 26, label,
                    "text;html=1;align=left;verticalAlign=middle;strokeColor=none;fillColor=none;fontSize=11;",
                )
                cx += 46 + lw + 14
            elif kind == "line":
                _, style, label, lw = item
                self.vertex(f"leg_p1_{idx}", cx, y + 26, 1, 1, "", "point;")
                self.vertex(f"leg_p2_{idx}", cx + 42, y + 26, 1, 1, "", "point;")
                self.edge(f"leg_e_{idx}", f"leg_p1_{idx}", f"leg_p2_{idx}", style)
                self.vertex(
                    f"leg_t_{idx}", cx + 48, y + 13, lw, 26, label,
                    "text;html=1;align=left;verticalAlign=middle;strokeColor=none;fillColor=none;fontSize=11;",
                )
                cx += 48 + lw + 14

    def build(self):
        cells_xml = "\n".join(self.cells)
        return (
            '<mxfile host="Electron" agent="Antigravity">\n'
            f'  <diagram id="{self.diagram_id}" name="{escape(self.name, {chr(34): "&quot;"})}">\n'
            f'    <mxGraphModel dx="{self.width + 40}" dy="{self.height + 80}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.width}" pageHeight="{self.height}" math="0" shadow="0">\n'
            '      <root>\n'
            '        <mxCell id="0" />\n'
            '        <mxCell id="1" parent="0" />\n'
            f'{cells_xml}\n'
            '      </root>\n'
            '    </mxGraphModel>\n'
            '  </diagram>\n'
            '</mxfile>\n'
        )


PILL = "rounded=1;arcSize=50;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#1f2937;strokeWidth=1.5;fontSize=11;"
MAP_Y = "shape=parallelogram;perimeter=parallelogramPerimeter;whiteSpace=wrap;html=1;fixedSize=1;size=12;fillColor=#fff2cc;strokeColor=#d6b656;strokeWidth=1.2;fontSize=11;"
ORIG = "rounded=1;whiteSpace=wrap;html=1;fillColor=#eaeff5;strokeColor=#8a9bb0;fontSize=11;"
LOSS = "rounded=1;whiteSpace=wrap;html=1;fillColor=#fce8e6;strokeColor=#c0392b;strokeWidth=1.2;fontSize=11;"

GREEN_BOX = "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 4;fillColor=#f4fbf5;strokeColor=#2e7d32;strokeWidth=1.5;fontSize=12;fontStyle=1;verticalAlign=top;spacingTop=6;fontColor=#1b5e20;"
GREEN_NODE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;"

PURPLE_BOX = "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 4;fillColor=#faf6ff;strokeColor=#7e57c2;strokeWidth=1.5;fontSize=12;fontStyle=1;verticalAlign=top;spacingTop=6;fontColor=#4a148c;"
PURPLE_NODE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#e1d5e7;strokeColor=#9673a6;fontSize=11;"

BLUE_BOX = "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 4;fillColor=#f3f8ff;strokeColor=#1e6091;strokeWidth=1.5;fontSize=12;fontStyle=1;verticalAlign=top;spacingTop=6;fontColor=#1e3a8a;"
SUB_BOX = "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=4 4;fillColor=#ffffff;strokeColor=#94a3b8;strokeWidth=1.2;fontSize=11.5;fontStyle=1;verticalAlign=top;spacingTop=5;fontColor=#1e293b;"
BLUE_NODE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=11;"
FROZEN_BOX = "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=4 4;fillColor=#eef2f6;strokeColor=#64748b;strokeWidth=1.2;fontSize=10.5;fontStyle=1;verticalAlign=top;spacingTop=4;fontColor=#334155;"
FROZEN_NODE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#e2e8f0;strokeColor=#64748b;fontSize=11;"
AMBER_NODE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffe6cc;strokeColor=#d79b00;fontSize=11;"


def build_rlh():
    d = DrawioBuilder("rlh-block", "② Nhánh định vị phản xạ RLH", 1640, 585)

    # Top container: RLH inference on G_R decoder
    d.vertex(
        "rlh_infer_box", 210, 20, 1170, 205,
        "② Nhánh định vị phản xạ RLH — Gắn trên Decoder G_R (34.017 tham số)",
        GREEN_BOX,
    )
    d.vertex("in_z3", 20, 62, 150, 44, "<b>z<sub>3</sub></b> (1/4, 128 kênh)", PILL)
    d.vertex("in_z1", 20, 154, 150, 44, "<b>z<sub>1</sub></b> (1/1, 64 kênh)", PILL)

    d.vertex("red_low", 230, 60, 135, 48, "Conv 1×1<br>(128 → 32)", GREEN_NODE)
    d.vertex("up_z3", 395, 60, 150, 48, "Nội suy song tuyến tính<br>(↑ độ phân giải 1/1)", GREEN_NODE)
    d.vertex("red_high", 230, 152, 135, 48, "Conv 1×1<br>(64 → 32)", GREEN_NODE)

    d.vertex("concat_feat", 575, 102, 130, 56, "Ghép kênh<br>→ <b>64 kênh (1/1)</b>", GREEN_NODE)
    d.vertex("conv1", 735, 96, 155, 68, "Conv 3×3 (64 → 32)<br>GroupNorm (8 nhóm)<br>+ ReLU", GREEN_NODE)
    d.vertex("conv2", 920, 96, 165, 68, "Conv 3×3, d = 2 (32 → 32)<br>GroupNorm (8 nhóm)<br>+ ReLU", GREEN_NODE)
    d.vertex(
        "out_conv", 1115, 96, 240, 68,
        'Conv 1×1 (32 → 1) → <b>ℓ<sub>M</sub></b><br><font style="font-size:10px">std = 10<sup>-3</sup>, bias = logit(0,12)</font>',
        GREEN_NODE,
    )

    d.vertex("mhat_node", 1425, 102, 190, 56, "<b>M̂</b> = σ(ℓ<sub>M</sub>) ∈ [0, 1]<br>(3.17)", MAP_Y)
    d.vertex("gt_prior", 1425, 204, 190, 50, "<b>SACM+ / BandSACM</b><br>(G<sub>T</sub> — Prior &amp; Trộn vùng)", PILL)

    # Bottom container: M* label creation (no_grad)
    d.vertex(
        "label_box", 20, 265, 1030, 220,
        "Tạo nhãn vị trí mềm M* (no_grad — áp dụng cho cả Syn & Real)",
        FROZEN_BOX.replace("fontSize=10.5", "fontSize=12"),
    )
    d.vertex("syn_in", 40, 308, 145, 44, "<b>R<sub>gt</sub></b> (Ảnh tổng hợp)", PILL)
    d.vertex("syn_relu", 220, 308, 155, 44, "R = max(R<sub>gt</sub>, 0)", FROZEN_NODE)

    d.vertex("real_in", 40, 396, 145, 44, "<b>I, T</b> (Ảnh thật)", PILL)
    d.vertex(
        "est_a", 220, 382, 265, 72,
        'Ước lượng hệ số truyền <b>â</b> (từng ảnh, kênh)<br><font style="font-size:10px">Gauss σ=3, phân vị 5% của Ī/T̄ (T̄ &gt; 0,05)<br>kẹp [0,8; 1,0] (ngưỡng 100 / 65.536 điểm)</font>',
        FROZEN_NODE,
    )
    d.vertex("real_relu", 515, 396, 145, 44, "R = max(I − â ⊙ T, 0)", FROZEN_NODE)

    d.vertex(
        "gauss_max", 690, 338, 175, 72,
        "Lọc Gauss σ = 3<br>(r = 9, padding phản chiếu)<br>→ max theo kênh → <b>m</b>",
        FROZEN_NODE,
    )
    d.vertex("mstar_node", 890, 342, 145, 64, "<b>M*</b> = clip((m−0,02)/0,08)<br>∈ [0, 1]  (3.18)", MAP_Y)

    # Loss block
    d.vertex(
        "loss_loc", 1120, 336, 250, 76,
        "<b>ℒ<sub>loc</sub></b> = BCE(ℓ<sub>M</sub>, M*)<br>+ 0,5 · Dice(M̂, M*)  (3.19)",
        LOSS,
    )
    d.vertex(
        "loss_grad", 1425, 344, 190, 60,
        "λ<sub>loc</sub> = 0,1 | lr = 10<sup>-4</sup><br><b>Gradient → Decoder G<sub>R</sub></b>",
        LOSS,
    )

    # Edges — Top inference
    e_gr = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#2e7d32;strokeWidth=1.4;"
    d.edge("e_z3_rl", "in_z3", "red_low", e_gr)
    d.edge("e_rl_up", "red_low", "up_z3", e_gr)
    d.edge("e_z1_rh", "in_z1", "red_high", e_gr)
    d.edge("e_up_cat", "up_z3", "concat_feat", e_gr, points=[(558, 84), (558, 118)])
    d.edge("e_rh_cat", "red_high", "concat_feat", e_gr, points=[(558, 176), (558, 142)])
    d.edge("e_cat_c1", "concat_feat", "conv1", e_gr)
    d.edge("e_c1_c2", "conv1", "conv2", e_gr)
    d.edge("e_c2_out", "conv2", "out_conv", e_gr)
    d.edge("e_out_m", "out_conv", "mhat_node", e_gr)
    d.edge(
        "e_m_gt", "mhat_node", "gt_prior",
        "edgeStyle=orthogonalEdgeStyle;rounded=1;dashed=1;dashPattern=6 4;strokeColor=#b45309;strokeWidth=1.4;fontSize=10;fontColor=#92400e;exitX=0.5;exitY=1;entryX=0.5;entryY=0;",
        value="detach", label_pos=(0.0, 26),
    )

    # Edges — Bottom label pipeline
    e_lbl = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#475569;strokeWidth=1.3;"
    d.edge("e_sy_r", "syn_in", "syn_relu", e_lbl)
    d.edge("e_re_a", "real_in", "est_a", e_lbl)
    d.edge("e_a_rr", "est_a", "real_relu", e_lbl)
    d.edge("e_sr_gm", "syn_relu", "gauss_max", e_lbl, points=[(672, 330), (672, 360)])
    d.edge("e_rr_gm", "real_relu", "gauss_max", e_lbl, points=[(672, 418), (672, 388)])
    d.edge("e_gm_ms", "gauss_max", "mstar_node", e_lbl)

    # Edges to L_loc
    e_loss = "edgeStyle=orthogonalEdgeStyle;rounded=1;dashed=1;dashPattern=5 4;strokeColor=#c0392b;strokeWidth=1.4;"
    d.edge("e_ms_loc", "mstar_node", "loss_loc", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#475569;strokeWidth=1.4;")
    d.edge(
        "e_lm_loc", "out_conv", "loss_loc",
        e_loss + "exitX=0.5;exitY=1;entryX=0.5;entryY=0;",
        value="ℓ_M", label_pos=(-0.1, 14),
    )
    d.edge(
        "e_mh_loc", "mhat_node", "loss_loc",
        e_loss + "exitX=0;exitY=0.78;entryX=0.82;entryY=0;",
        value="M̂", label_pos=(-0.35, -12),
        points=[(1395, 146), (1395, 290), (1325, 290)],
    )
    d.edge("e_loc_g", "loss_loc", "loss_grad", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#c0392b;strokeWidth=1.5;")

    d.add_legend(20, 510, 1595, [
        ("box", PILL, "Đầu vào / đầu ra (G_R, G_T)", 160),
        ("box", GREEN_NODE, "Khối RLH (học được, 34.017 tham số)", 215),
        ("box", MAP_Y, "Bản đồ vị trí M̂, M*", 135),
        ("box", LOSS, "Mất mát &amp; gradient (chỉ khi train)", 195),
        ("line", "edgeStyle=none;dashed=1;dashPattern=6 4;strokeColor=#b45309;strokeWidth=1.4;", "Không gradient (detach)", 145),
        ("line", "edgeStyle=none;dashed=1;dashPattern=5 4;strokeColor=#c0392b;strokeWidth=1.4;", "Luồng giám sát khi huấn luyện", 170),
    ])

    return d.build()


def build_band_sacm():
    d = DrawioBuilder("band-sacm-block", "③ Khối BandSACM (cấu hình 3320)", 2060, 680)

    d.vertex(
        "band_box", 230, 20, 1345, 465,
        "③ Khối BandSACM (cấu hình 3320: minh họa L = 2 tại upy3, upy4 — 3 dải LL₂, H₂, H₁ | upy2: L = 1 bỏ nhánh tinh chỉnh H₁ | Tổng 3 khối: 770.592 tham số)",
        PURPLE_BOX,
    )

    # Inputs (left)
    d.vertex("in_fi", 25, 72, 165, 38, "<b>F<sub>I</sub></b> (C × H × W)", PILL)
    d.vertex("in_fr", 25, 126, 165, 38, "<b>F<sub>R</sub></b> (C × H × W)", PILL)
    d.vertex("in_fdec", 25, 180, 165, 38, "<b>F<sub>dec</sub></b> (C × H × W)", PILL)
    d.vertex(
        "in_p", 15, 255, 185, 62,
        '<b>p</b>: 5 kênh (detach)<br><font style="font-size:10px">3 kênh R̂ + M̂<sub>avg</sub> + M̂<sub>max</sub></font>',
        MAP_Y,
    )
    d.vertex("in_mhat", 15, 368, 185, 48, "<b>M̂</b> từ RLH<br>(chọn head in / out)", MAP_Y)

    # Col 1: DWT & p_S
    d.vertex(
        "dwt_box", 250, 68, 165, 158,
        '<b>Haar DWT 2D</b> (3.20)<br>(L = 2 mức, đệm replicate)<br><font style="font-size:10px">→ LL₂, H₂ ở S = (H/4, W/4)<br>→ H₁ (LH₁, HL₁, HH₁)<br>ở S₁ = (H/2, W/2)</font>',
        PURPLE_NODE,
    )
    d.vertex(
        "pool_p", 250, 255, 165, 62,
        'Thu <b>p</b> về S:<br><font style="font-size:10px">4 kênh đầu: AdaptiveAvgPool<br>M̂<sub>max</sub>: AdaptiveMaxPool</font>',
        PURPLE_NODE,
    )

    # Col 2: Shared trunk at S
    d.vertex("pool_h1", 445, 68, 165, 52, "H₁ (F<sub>I</sub>, F<sub>R</sub>, F<sub>dec</sub>)<br>→ AvgPool 2×2 về S", PURPLE_NODE)
    d.vertex(
        "compress", 445, 168, 165, 78,
        "Ghép các dải + p<sub>S</sub><br>Conv 1×1 → C<sub>mid</sub> = min(C/2, 64)<br>GroupNorm + ReLU",
        PURPLE_NODE,
    )
    d.vertex("dw_h", 445, 286, 165, 62, "DWConv 3×3 (d=1 // d=3)<br>+ ReLU → <b>h</b> (tại S)", PURPLE_NODE)

    # Col 3: 3 Head Branches
    # Row 1: Coarse bands (LL2, H2)
    d.vertex("head_coarse", 660, 64, 165, 58, "Head dải thô (Conv 1×1)<br><i>in / out</i> (zero-init)", PURPLE_NODE)
    d.vertex("mix_coarse", 865, 60, 195, 66, "Trộn theo M̂<sub>S</sub> → <b>(α<sub>LL₂</sub>, g<sub>LL₂</sub>)</b><br>&amp; <b>(α<sub>H₂</sub>, g<sub>H₂</sub>)</b>  (3.21)–(3.22)", PURPLE_NODE)

    # Row 2: Fine band H1 at S1
    d.vertex(
        "h1_prep", 660, 184, 165, 76,
        '↑ bilinear <b>h</b> lên S₁<br>+ ghép H₁(F<sub>I</sub>), H₁(F<sub>R</sub>)<br><font style="font-size:10px">(6C kênh ở S₁ = H/2, W/2)</font>',
        PURPLE_NODE,
    )
    d.vertex(
        "h1_ref", 865, 184, 195, 76,
        "Tinh chỉnh dải H₁:<br>Conv 1×1 → 32, GN(8), ReLU<br>→ Conv 3×3 → 32, ReLU",
        PURPLE_NODE,
    )
    d.vertex(
        "h1_head", 1090, 184, 175, 76,
        "Head H₁ (Conv 1×1, zero-init)<br>+ trộn theo M̂<sub>S₁</sub><br>→ <b>(α<sub>H₁</sub>, g<sub>H₁</sub>)</b>  (3.21)–(3.22)",
        PURPLE_NODE,
    )

    # Row 3: Mask logit delta
    d.vertex("head_mask", 660, 355, 165, 64, "Head mặt nạ (Conv 1×1)<br><i>in / out</i> (zero-init)<br>+ trộn M̂<sub>S</sub> → <b>Δℓ<sub>S</sub></b> (3.25)", PURPLE_NODE)
    d.vertex("up_dlogit", 865, 360, 195, 54, "↑ bilinear về (H, W)<br>+ cắt phần đệm → <b>Δℓ</b>", PURPLE_NODE)

    # Col 4: Per-band gated subtraction & IDWT
    d.vertex("sub_ll2", 1300, 56, 250, 56, "<b>Dải LL₂</b>:<br>D<sub>LL₂</sub> = g<sub>LL₂</sub> ⊙ (F<sub>I,LL₂</sub> − α<sub>LL₂</sub> ⊙ F<sub>R,LL₂</sub>)  (3.23)", PURPLE_NODE)
    d.vertex("sub_h2", 1300, 132, 250, 56, "<b>Dải H₂</b>:<br>D<sub>H₂</sub> = g<sub>H₂</sub> ⊙ (F<sub>I,H₂</sub> − α<sub>H₂</sub> ⊙ F<sub>R,H₂</sub>)  (3.23)", PURPLE_NODE)
    d.vertex("sub_h1", 1300, 210, 250, 56, "<b>Dải H₁</b>:<br>D<sub>H₁</sub> = g<sub>H₁</sub> ⊙ (F<sub>I,H₁</sub> − α<sub>H₁</sub> ⊙ F<sub>R,H₁</sub>)  (3.23)", PURPLE_NODE)
    d.vertex("idwt_box", 1325, 315, 200, 70, "<b>Haar IDWT 2 mức</b><br>+ cắt phần đệm về (H, W)<br>→ <b>F<sub>diff</sub></b> (3.24)", PURPLE_NODE)

    # Right RAG integration
    d.vertex("pconv_rag", 1615, 315, 160, 70, "Partial Conv 3×3<br>trên [F<sub>diff</sub>, F<sub>dec</sub>] ⊙ M<br>÷ (M̄ + ε)", ORIG)
    d.vertex("bn_rag", 1800, 320, 135, 60, "BN → ReLU<br>→ Conv RAG", ORIG)
    d.vertex("out_fout", 1955, 328, 85, 44, "<b>F̂<sub>out</sub></b> (3.16)", PILL)

    # Bottom RAG mask blocks (below band_box)
    d.vertex("mask_gene", 640, 535, 205, 44, "<b>MASK_GENE gốc</b>: ℓ<sub>e</sub><sup>raw</sup>, ℓ<sub>d</sub><sup>raw</sup>", ORIG)
    d.vertex("m_d", 895, 550, 175, 40, "M<sub>d</sub> = σ(ℓ<sub>d</sub><sup>raw</sup>)  (3.14)", ORIG)
    d.vertex("m_e", 1100, 505, 190, 44, "M<sub>e</sub> = σ(ℓ<sub>e</sub><sup>raw</sup> + Δℓ)  (3.14)", PURPLE_NODE)
    d.vertex("mask_cat", 1350, 520, 150, 44, "<b>M</b> = [M<sub>e</sub>, M<sub>d</sub>]", ORIG)

    # Edges
    e_in = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1f2937;strokeWidth=1.3;"
    e_pu = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#7e57c2;strokeWidth=1.3;"
    e_dash = "edgeStyle=orthogonalEdgeStyle;rounded=1;dashed=1;dashPattern=6 4;strokeColor=#b45309;strokeWidth=1.2;"

    d.edge("e_fi_dwt", "in_fi", "dwt_box", e_in, points=[(212, 91), (212, 115)])
    d.edge("e_fr_dwt", "in_fr", "dwt_box", e_in)
    d.edge("e_fd_dwt", "in_fdec", "dwt_box", e_in, points=[(212, 199), (212, 175)])
    d.edge("e_p_pool", "in_p", "pool_p", e_in)

    d.edge("e_dwt_ph1", "dwt_box", "pool_h1", e_pu, points=[(430, 94), (430, 94)])
    d.edge("e_dwt_cmp", "dwt_box", "compress", e_pu, points=[(430, 160), (430, 192)])
    d.edge("e_ph1_cmp", "pool_h1", "compress", e_pu)
    d.edge("e_pp_cmp", "pool_p", "compress", e_pu, points=[(430, 286), (430, 224)])
    d.edge("e_cmp_h", "compress", "dw_h", e_pu)

    # h -> 3 heads
    d.edge("e_h_hc", "dw_h", "head_coarse", e_pu, points=[(635, 317), (635, 93)])
    d.edge("e_h_h1p", "dw_h", "h1_prep", e_pu, points=[(635, 317), (635, 222)])
    d.edge("e_h_hm", "dw_h", "head_mask", e_pu, points=[(635, 317), (635, 387)])

    # H1 features from DWT into h1_prep (routed cleanly at y=148)
    d.edge("e_dwt_h1p", "dwt_box", "h1_prep", e_pu, points=[(430, 148), (625, 148), (625, 206)])

    d.edge("e_hc_mc", "head_coarse", "mix_coarse", e_pu)
    d.edge("e_h1p_r", "h1_prep", "h1_ref", e_pu)
    d.edge("e_h1r_h", "h1_ref", "h1_head", e_pu)
    d.edge("e_hm_up", "head_mask", "up_dlogit", e_pu)

    # M_hat mixing lines (clean rail at y=442)
    d.edge("e_m_mc", "in_mhat", "mix_coarse", e_dash, points=[(205, 392), (205, 442), (845, 442), (845, 112)])
    d.edge("e_m_h1", "in_mhat", "h1_head", e_dash, points=[(205, 392), (205, 442), (1075, 442), (1075, 236)])
    d.edge("e_m_hm", "in_mhat", "head_mask", e_dash, points=[(205, 392), (205, 442), (648, 442), (648, 402)])

    # Heads -> per-band subtraction
    d.edge("e_mc_ll2", "mix_coarse", "sub_ll2", e_pu, points=[(1275, 84), (1275, 84)])
    d.edge("e_mc_h2", "mix_coarse", "sub_h2", e_pu, points=[(1275, 102), (1275, 160)])
    d.edge("e_h1_sh1", "h1_head", "sub_h1", e_pu, points=[(1275, 222), (1275, 238)])

    # Sub -> IDWT
    d.edge("e_sll_id", "sub_ll2", "idwt_box", e_pu, points=[(1562, 84), (1562, 332)])
    d.edge("e_sh2_id", "sub_h2", "idwt_box", e_pu, points=[(1562, 160), (1562, 348)])
    d.edge("e_sh1_id", "sub_h1", "idwt_box", e_pu, points=[(1562, 238), (1562, 362)])

    # Mask Gene + Delta logit -> M -> Partial Conv
    d.edge("e_dl_me", "up_dlogit", "m_e", e_pu, points=[(1072, 387), (1072, 520)])
    d.edge("e_mg_me", "mask_gene", "m_e", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#64748b;strokeWidth=1.3;", points=[(868, 550), (868, 527)])
    d.edge("e_mg_md", "mask_gene", "m_d", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#64748b;strokeWidth=1.3;", points=[(868, 565), (868, 570)])
    d.edge("e_me_mc", "m_e", "mask_cat", e_pu, points=[(1315, 527), (1315, 534)])
    d.edge("e_md_mc", "m_d", "mask_cat", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#64748b;strokeWidth=1.3;", points=[(1315, 570), (1315, 550)])

    d.edge("e_id_pc", "idwt_box", "pconv_rag", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1f2937;strokeWidth=1.4;")
    d.edge("e_mc_pc", "mask_cat", "pconv_rag", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1f2937;strokeWidth=1.4;", points=[(1695, 542)])
    d.edge("e_pc_bn", "pconv_rag", "bn_rag", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1f2937;strokeWidth=1.4;")
    d.edge("e_bn_out", "bn_rag", "out_fout", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1f2937;strokeWidth=1.5;")

    d.add_legend(15, 610, 1270, [
        ("box", PILL, "Đầu vào / đầu ra", 110),
        ("box", PURPLE_NODE, "Khối BandSACM (mới)", 140),
        ("box", ORIG, "Khối RAGNet gốc", 115),
        ("box", MAP_Y, "Bản đồ tiên nghiệm p / M̂", 150),
        ("line", "edgeStyle=none;dashed=1;dashPattern=6 4;strokeColor=#b45309;strokeWidth=1.3;", "Không gradient / trộn M̂", 170),
    ])

    return d.build()


def build_spf_b2():
    d = DrawioBuilder("spf-b2-block", "④ Nhánh ngữ nghĩa SPF — Phiên bản B2", 1680, 650)

    d.vertex(
        "spf_box", 20, 15, 1640, 555,
        "④ Nhánh ngữ nghĩa SPF — Phiên bản B2 (ConvNeXt-T 3 stage đóng băng: 12,35M | SemFusion học được: 2,85M)",
        BLUE_BOX,
    )

    # Left Panel: Parallel B2 Architecture
    d.vertex("left_panel", 36, 52, 1030, 502, "Kiến trúc ghép song song trên 3 stage (B2)", SUB_BOX)
    d.vertex("in_img", 50, 224, 120, 68, "<b>Ảnh vào</b><br>(BGR → RGB,<br>chuẩn ImageNet)", PILL)

    # Frozen ConvNeXt-T row
    d.vertex("cn_frame", 190, 82, 860, 96, "ConvNeXt-T đóng băng (stem → stage2, chế độ eval, 12,35M)", FROZEN_BOX)
    d.vertex("cn_stem", 206, 114, 155, 50, "ConvNeXt-T<br>Stem + Stage 0", FROZEN_NODE)
    d.vertex("c1", 450, 114, 120, 50, "<b>c<sub>1</sub></b> (1/4, 96)", FROZEN_NODE)
    d.vertex("cn_s1", 592, 114, 75, 50, "Stage 1", FROZEN_NODE)
    d.vertex("c2", 690, 114, 120, 50, "<b>c<sub>2</sub></b> (1/8, 192)", FROZEN_NODE)
    d.vertex("cn_s2", 832, 114, 75, 50, "Stage 2", FROZEN_NODE)
    d.vertex("c3", 928, 114, 110, 50, "<b>c<sub>3</sub></b> (1/16, 384)", FROZEN_NODE)

    # Pyramid in middle band
    d.vertex("pyr_mid", 225, 222, 175, 58, "<b>Pyramid (1 khối)</b><br>→ <b>P<sub>sem</sub></b> (64, 1/4)  (3.28)", BLUE_NODE)

    # VGG-19 row
    d.vertex("x1", 206, 336, 98, 50, "<b>x<sub>1</sub></b> (1/1, 64)", ORIG)
    d.vertex("x2", 324, 336, 102, 50, "<b>x<sub>2</sub></b> (1/2, 128)", ORIG)
    d.vertex("x3", 450, 336, 120, 50, "<b>x<sub>3</sub></b> (1/4, 256)", ORIG)
    d.vertex("x4", 690, 336, 120, 50, "<b>x<sub>4</sub></b> (1/8, 512)", ORIG)
    d.vertex("x5", 928, 336, 110, 50, "<b>x<sub>5</sub></b> (1/16, 512)", ORIG)

    # Mode summary cards at bottom of left panel
    d.vertex(
        "mode_gr", 50, 424, 490, 114,
        "<b>G<sub>R</sub> (Trao đổi hai chiều — 1.487.520 ≈ 1,49M tham số):</b><br>• ConvNeXt-T chạy xen kẽ với VGG-19 trên ảnh quan sát <i>I</i><br>• Có <b>Adapter ×2</b> (VGG → backbone) tại 1/4 và 1/8; không đặt ở 1/16<br>• Tối ưu nhóm <i>sem</i> với tốc độ học <i>lr = 10<sup>-4</sup></i>",
        "rounded=1;whiteSpace=wrap;html=1;fillColor=#eff6ff;strokeColor=#3b82f6;align=left;spacingLeft=10;spacingRight=8;fontSize=10.5;",
    )
    d.vertex(
        "mode_gt", 558, 424, 492, 114,
        "<b>G<sub>T</sub> (Một chiều, dùng chung — 1.362.816 ≈ 1,36M tham số):</b><br>• Backbone trích sẵn (c<sub>1</sub>, c<sub>2</sub>, c<sub>3</sub>) rồi hợp nhất 1 chiều vào VGG<br>• Chạy trên <b>R̂</b> (<i>có gradient</i> về G<sub>R</sub>) và trên <b>I</b> (<i>no_grad</i>)<br>• Dùng chung 1 bộ <b>SemFusion</b> cho cả E<sub>I</sub> và E<sub>R</sub>; không có Adapter",
        "rounded=1;whiteSpace=wrap;html=1;fillColor=#eff6ff;strokeColor=#3b82f6;align=left;spacingLeft=10;spacingRight=8;fontSize=10.5;",
    )

    # Right Panel: Detail of 3 trainable sub-modules
    d.vertex("right_panel", 1086, 52, 556, 502, "Chi tiết cấu trúc 3 khối học được (SemFusion)", SUB_BOX)

    # 1. Fuse
    d.vertex("fuse_det", 1102, 86, 524, 158, "Khối Fuse (3.26) — Hợp nhất ngang (×3) &amp; dọc (×2)", SUB_BOX)
    d.vertex("f_inc", 1116, 120, 88, 40, "↑c → GN<sub>1</sub>", BLUE_NODE)
    d.vertex("f_inf", 1116, 184, 88, 40, "F → GN<sub>1</sub>", ORIG)
    d.vertex("f_w", 1228, 118, 145, 42, "<b>W</b> (Conv 1×1, 0-init)", BLUE_NODE)
    d.vertex("f_gate", 1228, 178, 145, 50, "Ghép → Conv 1×1<br>→ σ → cổng <b>g</b>", BLUE_NODE)
    d.vertex("f_mul", 1400, 148, 72, 42, "g ⊙ W(·)", BLUE_NODE)
    d.vertex("f_add", 1495, 142, 118, 54, '<b>F ← F + (·)</b><br><font style="font-size:9.5px">GN<sub>1</sub> trên C×H×W</font>', BLUE_NODE)

    # 2. Adapter
    d.vertex("adp_det", 1102, 258, 524, 108, "Khối Adapter (3.27) — Phản hồi VGG → ConvNeXt (chỉ có ở G_R)", SUB_BOX)
    d.vertex("a_in", 1116, 298, 130, 44, "x → Resize → GN<sub>1</sub>", ORIG)
    d.vertex("a_w", 1274, 298, 162, 44, "<b>W<sub>a</sub></b> (Conv 1×1, 0-init)", AMBER_NODE)
    d.vertex("a_add", 1464, 298, 148, 44, "<b>c ← c + W<sub>a</sub>(·)</b>", FROZEN_NODE)

    # 3. Pyramid
    d.vertex("pyr_det", 1102, 380, 524, 158, "Khối Pyramid (3.28) — Gom 3 tầng c₁, c₂, c₃ (sâu → nông)", SUB_BOX)
    d.vertex("p_in", 1116, 434, 96, 62, "<b>c<sub>1</sub>, c<sub>2</sub>, c<sub>3</sub></b><br>(96, 192, 384)", FROZEN_NODE)
    d.vertex("p_lat", 1236, 430, 135, 70, "Lat<sub>i</sub>: GN<sub>1</sub> + Conv 1×1<br>→ 64 kênh (i = 1..3)<br>↑ 1/4 &amp; Cộng tổng", BLUE_NODE)
    d.vertex("p_mix", 1396, 436, 126, 58, "Mix: GELU<br>→ Conv 3×3 (64→64)", BLUE_NODE)
    d.vertex("p_out", 1542, 442, 72, 46, "<b>P<sub>sem</sub></b><br>(1/4, 64)", BLUE_NODE)

    # Edges — Left Panel
    e_img = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1f2937;strokeWidth=1.4;"
    e_cn = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#475569;strokeWidth=1.4;"
    e_vgg = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#64748b;strokeWidth=1.4;"
    e_fuse = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#1e6091;strokeWidth=1.5;fontSize=9.5;fontColor=#1e3a8a;"
    e_adp = "edgeStyle=orthogonalEdgeStyle;rounded=1;dashed=1;dashPattern=5 4;strokeColor=#d97706;strokeWidth=1.4;fontSize=9.5;fontColor=#b45309;"

    d.edge("e_img_cn", "in_img", "cn_stem", e_img, points=[(180, 240), (180, 139)])
    d.edge("e_img_vg", "in_img", "x1", e_img, points=[(180, 272), (180, 361)])

    d.edge("e_st_c1", "cn_stem", "c1", e_cn)
    d.edge("e_c1_s1", "c1", "cn_s1", e_cn)
    d.edge("e_s1_c2", "cn_s1", "c2", e_cn)
    d.edge("e_c2_s2", "c2", "cn_s2", e_cn)
    d.edge("e_s2_c3", "cn_s2", "c3", e_cn)

    d.edge("e_x1_x2", "x1", "x2", e_vgg)
    d.edge("e_x2_x3", "x2", "x3", e_vgg)
    d.edge("e_x3_x4", "x3", "x4", e_vgg)
    d.edge("e_x4_x5", "x4", "x5", e_vgg)

    # Horizontal Fuse (c1->x3, c2->x4, c3->x5) and Feedback Adapter (x3->c1, x4->c2)
    d.edge(
        "e_f1", "c1", "x3",
        e_fuse + "exitX=0.30;exitY=1;entryX=0.30;entryY=0;",
        value="Fuse 96→256", label_pos=(0.0, -34),
    )
    d.edge(
        "e_a1", "x3", "c1",
        e_adp + "exitX=0.72;exitY=0;entryX=0.72;entryY=1;",
        value="Adapter (G<sub>R</sub>)", label_pos=(0.0, 34),
    )
    d.edge(
        "e_f2", "c2", "x4",
        e_fuse + "exitX=0.30;exitY=1;entryX=0.30;entryY=0;",
        value="Fuse 192→512", label_pos=(0.0, -36),
    )
    d.edge(
        "e_a2", "x4", "c2",
        e_adp + "exitX=0.72;exitY=0;entryX=0.72;entryY=1;",
        value="Adapter (G<sub>R</sub>)", label_pos=(0.0, 34),
    )
    d.edge(
        "e_f3", "c3", "x5",
        e_fuse + "exitX=0.5;exitY=1;entryX=0.5;entryY=0;",
        value="Fuse 384→512", label_pos=(0.0, -38),
    )

    # Pyramid connections (c1, c2, c3 -> pyr_mid -> x1, x2)
    d.edge("e_c1_p", "c1", "pyr_mid", e_fuse + "exitX=0.15;exitY=1;entryX=0.75;entryY=0;", points=[(468, 198), (356, 198)])
    d.edge("e_c2_p", "c2", "pyr_mid", e_fuse + "exitX=0.15;exitY=1;entryX=0.75;entryY=0;", points=[(708, 198), (356, 198)])
    d.edge("e_c3_p", "c3", "pyr_mid", e_fuse + "exitX=0.15;exitY=1;entryX=0.75;entryY=0;", points=[(945, 198), (356, 198)])
    d.edge("e_p_x1", "pyr_mid", "x1", e_fuse + "exitX=0.30;exitY=1;entryX=0.5;entryY=0;", value="Fuse 64→64", label_pos=(-0.2, -32), points=[(278, 304), (255, 304)])
    d.edge("e_p_x2", "pyr_mid", "x2", e_fuse + "exitX=0.70;exitY=1;entryX=0.5;entryY=0;", value="Fuse 64→128", label_pos=(-0.2, 34), points=[(348, 304), (375, 304)])

    # Edges — Right Panel (Fuse, Adapter, Pyramid details)
    d.edge("e_fc_w", "f_inc", "f_w", e_fuse)
    d.edge("e_fc_g", "f_inc", "f_gate", e_fuse, points=[(1214, 140), (1214, 192)])
    d.edge("e_ff_g", "f_inf", "f_gate", e_fuse, points=[(1214, 204), (1214, 212)])
    d.edge("e_fw_m", "f_w", "f_mul", e_fuse, points=[(1388, 139), (1388, 160)])
    d.edge("e_fg_m", "f_gate", "f_mul", e_fuse, points=[(1388, 203), (1388, 178)])
    d.edge("e_fm_a", "f_mul", "f_add", e_fuse)
    d.edge("e_ff_a", "f_inf", "f_add", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#64748b;strokeWidth=1.1;exitX=0.5;exitY=1;entryX=0.5;entryY=1;", points=[(1160, 236), (1554, 236)])

    d.edge("e_ai_w", "a_in", "a_w", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#d97706;strokeWidth=1.4;")
    d.edge("e_aw_c", "a_w", "a_add", "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#d97706;strokeWidth=1.4;")

    d.edge("e_pi_l", "p_in", "p_lat", e_fuse)
    d.edge("e_pl_m", "p_lat", "p_mix", e_fuse)
    d.edge("e_pm_o", "p_mix", "p_out", e_fuse)

    d.add_legend(20, 586, 1290, [
        ("box", FROZEN_NODE, "ConvNeXt-T đóng băng (12,35M)", 180),
        ("box", ORIG, "VGG-19 gốc", 85),
        ("box", BLUE_NODE, "SemFusion học được (2,85M)", 175),
        ("box", AMBER_NODE, "Adapter (chỉ có ở G_R)", 140),
        ("line", "edgeStyle=none;strokeColor=#1e6091;strokeWidth=1.5;", "Fuse (ConvNeXt → VGG, 0-init)", 190),
        ("line", "edgeStyle=none;dashed=1;dashPattern=5 4;strokeColor=#d97706;strokeWidth=1.4;", "Adapter (VGG → ConvNeXt)", 160),
    ])

    return d.build()


def validate_drawio(path, container_ids):
    tree = ET.parse(path)
    root = tree.getroot()
    cells = root.findall(".//mxCell")
    ids = set()
    vertices = {}
    edges = []
    for c in cells:
        cid = c.attrib.get("id")
        assert cid not in ids, f"{path}: duplicate id {cid}"
        ids.add(cid)
        if c.attrib.get("vertex") == "1":
            geom = c.find("mxGeometry")
            if geom is not None and "x" in geom.attrib:
                vertices[cid] = (
                    float(geom.attrib["x"]),
                    float(geom.attrib["y"]),
                    float(geom.attrib["width"]),
                    float(geom.attrib["height"]),
                    c.attrib.get("style", ""),
                )
        elif c.attrib.get("edge") == "1":
            edges.append((cid, c.attrib.get("source"), c.attrib.get("target")))

    for cid, src, dst in edges:
        assert src in ids, f"{path}: edge {cid} missing source {src}"
        assert dst in ids, f"{path}: edge {cid} missing target {dst}"

    # Check unintended box overlaps among leaf boxes (ignore containers & 1px points)
    leaf_ids = [k for k, v in vertices.items() if k not in container_ids and "point;" not in v[4] and "text;" not in v[4] and not k.startswith("leg_")]
    overlaps = []
    for i in range(len(leaf_ids)):
        a = leaf_ids[i]
        ax, ay, aw, ah, _ = vertices[a]
        for j in range(i + 1, len(leaf_ids)):
            b = leaf_ids[j]
            bx, by, bw, bh, _ = vertices[b]
            if ax < bx + bw - 2 and ax + aw - 2 > bx and ay < by + bh - 2 and ay + ah - 2 > by:
                overlaps.append((a, b))
    return len(cells), len(edges), overlaps


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    specs = [
        ("rlh_block.drawio", build_rlh(), {"rlh_infer_box", "label_box", "legend_box"}),
        ("band_sacm_block.drawio", build_band_sacm(), {"band_box", "legend_box"}),
        ("spf_b2_block.drawio", build_spf_b2(), {"spf_box", "left_panel", "right_panel", "cn_frame", "fuse_det", "adp_det", "pyr_det", "legend_box"}),
    ]
    for fname, xml_str, containers in specs:
        fpath = os.path.join(out_dir, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(xml_str)
        nc, ne, ov = validate_drawio(fpath, containers)
        print(f"OK {fname:24s} | cells={nc:3d} | edges={ne:2d} | leaf_overlaps={ov}")
        assert not ov, f"Found overlaps in {fname}: {ov}"


if __name__ == "__main__":
    main()
