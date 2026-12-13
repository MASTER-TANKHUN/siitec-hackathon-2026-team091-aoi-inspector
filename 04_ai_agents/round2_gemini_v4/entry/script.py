import time
import numpy as np
import cv2

# ทีม 091 อะไรนะ · รอบชิง
# 1) AI (OWLv2) หากรอบ "บอร์ด"  2) OpenCV หาพื้นสีฟ้าของบอร์ดในกรอบนั้น หมุนให้ตั้งตรง
# 3) เทียบกับแม่แบบบอร์ดดี 4 แบบ (ทั้งกลับหัว/กลับด้าน) -> รู้ว่าเป็นบอร์ดอะไร และหันทางไหน
# 4) รู้ทางแล้วก็รู้ว่าชิ้นส่วนแต่ละชิ้นต้องอยู่ตรงไหน -> ดูเฉพาะจุดนั้นว่ามีของไหม
# ทุกค่าวัดเทียบกับสีพื้นบอร์ดเอง จึงไม่ขึ้นกับแสง ระยะกล้อง หรือการหมุน

BOARD_MIN = 0.10   # คะแนน OWLv2 ขั้นต่ำของกรอบบอร์ด
L = 400            # ย่อ/ขยายบอร์ดให้ยาว 400 px ก่อนวัด
MATCH_MIN = 0.40   # ความเหมือน golden board ขั้นต่ำ ต่ำกว่านี้ = ยังเห็นบอร์ดไม่ชัด (ไฟดับ รอภาพถัดไป)

T = {                       # เกณฑ์ของคะแนนแต่ละชิ้น (part_scores) ต่ำกว่าเกณฑ์ = ชิ้นนั้นหาย
                            # ตั้งจาก VisA ชุด train 75% (ภาพตรง + ภาพจำลองหน้างาน) + รูปฝึก: ผิดน้อยสุด โดยปล่อยชิ้นหายผ่าน = ผิดหนัก 20 เท่า
    "grille": 0.50,         # ตะแกรง: รูปทรงเหมือนตะแกรงมาตรฐาน หรือมีลายถี่ · หักคะแนนถ้าในวงสว่างกว่าพื้นบอร์ดมาก (พลาสติกขาว)
    "U3": 0.59,             # ชิป U3 (ตัวตั้ง ซ้าย): รูปทรงเหมือนชิปมาตรฐาน + สีชิป
    "U2": 0.78,             # ชิป U2 (กลาง)
    "U1": 0.71,             # ชิป U1 (ขวา)
    "pot": 0.27,            # trimpot: สีฟ้าสว่างตรงตำแหน่ง trimpot
    "led_clear": 0.30,      # หลอดใส: รูปทรงเหมือนหลอดใสมาตรฐาน
    "led_black": 0.28,      # หลอดดำ: สีดำ หรือรูปทรงเหมือนหลอดดำมาตรฐาน
    "usb": 0.41,            # ช่อง USB: โลหะเงิน + รูปทรงเหมือนช่อง USB มาตรฐาน
}
VOTE = 5           # โหมดต่อเนื่อง: ตัดสินจากผลล่าสุดกี่ภาพ (กันไฟกะพริบ)

COLOR = {"ok": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}
NAME = {"front": "HC-SR04 front", "back": "HC-SR04 back", "irmod": "IR module", "fc75": "FC-75"}

# Golden board (แม่แบบบอร์ดดี) — วิธีมาตรฐานของเครื่องตรวจแผงวงจรในโรงงาน (AOI: Automated Optical Inspection)
# แต่ละแบบ = ค่าเฉลี่ยของบอร์ดปกติ 60 ตัว (ชุดข้อมูลสาธารณะ VisA ส่วน train) ซ้อนกันแล้วเฉลี่ยเป็นภาพเดียว
# จึงเป็น "หน้าตามาตรฐานของบอร์ดรุ่นนี้" ไม่ใช่ภาพของบอร์ดตัวใดตัวหนึ่ง และไม่มีรูปที่ใช้ทดสอบอยู่ในนี้
# ย่อเหลือ 32x12 ช่อง: ครึ่งแรก = ความสว่าง, ครึ่งหลัง = ตรงไหนเป็นพื้นฟ้า · 1 ตัวอักษร = 1 ช่อง (0-z = เข้ม-สว่าง)
GW, GH = 32, 12
TEMPLATES = {   # บอร์ดมาตรฐาน (golden board) ของแต่ละแบบ = ค่าเฉลี่ยจากบอร์ดปกติ 60 ตัว
    "front": "ggmjfedb9888agdggfjeeccbccba9e9chgnnoqrqpi966b9aa9d9cahmpqqnhibbggnupoppnnpd7edbd9hadmklnopptmbdgmstqmmnrtpqb9aaf8a8mkrqonmrsrldgstgcghhimtrj755566elsjgffggksrdjwebgkmomllspa55557ipigfjkmljkuems5eilmrrleqq956677kpchiknqokcsgoq3eillnoj9oofefcccnnbgillmlg7pgmu59ijijje6pkiijfcekq8ggiiiha7qdiui3afdd93fpmonnljlksf9eddd73fmdgkuj63224frhptsssssphrf95313eoghfciqsnkmqpgaipqpppplcfnpmlmqpjfgjnssssssssssrlmmmolqqsssssssssolpqsqliiiilqsroppoqorrsokihhinqppssojlkijlliorqrsssrsrlmmljjjfjppspjeaaaabdigprrsrssslmgdbaabcfkpsjcaaaaaaabgkrssssspldcaaaaaabdoqbaaaaaaaaachqsssssmgbaaaaaaaabmnaaaaaaaaaabgpssssskebaaaaaaaaallaaaaaaaaaaahqssssskebaaaaaaaaakobaaaaaaaaabkprsssqldcaaaaaaaabmrfaaaaaaaaaejfedddefccbaaaaaaaforodaaaaaaadnfbaaaaackddbaaaaadmoklqicbbbchosmfddddejppiecbbcgnlk",
    "back": "igcmronkcba9gjchefhiigddddddddeggdbabcccdkjhhjhhhjjmlimdb99999cedbcb7cfdnztx8h7cebkbwxzkei87888cokljkfmgnzrx8cfgjefbtszrgncbbbadqnnknlbalzvyammmmmm8uvzodennmnnpqnmkljaanzszaghgghhdurzlcbhkiklkolmjigaahzuy9higghhewtzkbbeihijipmomlibanzqw8mmmmmmcvvzobcnnnnnprolkoifdkyqxbfpnhhfcurzrfgcfmmfhfcjhddngdihkabcbbabbifkfgqb8988bfdgededdc989bgnghmic99adcba998adhfdcddddccbcdeeeeefdcbbcccbbbbfhgiooooooooooc6666669oooooooooolelmooooooojjjhbccbccelliooooooonloommookmm99aoooooooob99oniooooooha66bkgkoa9aooonnnooc98klfnnnnnnf7668ioooba9nba999bncb8mola89888f7669joooaa9m666666kcc9nok666666h866akooob99l666666jb99ook666666f7669joona8am877788mb8aook888778f7668jlmoaaaokkjkkkoca8nnjlkkkkkmlkklnejojjjooooooookkjokcnooooonnoooooooooookdoofhoooooooooooonfhoooooooooooonoonoooooooooooojc",
    "irmod": "caa9gqssugcccja9788bclhhjcccfghha868koqmrlijijbbbabgdpkln98bmomngbcfirzvvpqmnkcaa8bgbkghmbbdmpqqe98iiqutrokijlc886bf8heilbbdnmkka68fhaacefurpl9222af8d9flbbdputsb78ij702ddcclf8889efbhehlbacjjjhd98ik8109dddmppppqqoddaflaabhge9b47hmcaadfqlqqpnlpqoeefijbackmkcgcbmrooiomlfnqmjinpofciqoebdlmh8gfhknxzztnqkrqophopodabijbcdmjicffggpqrpojhhopppoppogmrsodcdmqndopslkwzzwhbbmooooopolnmpndcchhgbppppnhffdnppnkkhihllojjijpppppomppppohfjfmmmid75558dlb55bpppmdjijegnoa566j96cc75557dlggghpppj9db757kmcacak97gb65557bla66cpppoikgb5cnppmkoo98db75558cldaaepppi5ab959ikk55dpppppkkllopobaaeppppmok958hik55bppppppppppppd66bppppppmc5almpkhnocdhppmimpppjedhpppj9ed857lpgehdl99lpo85bpppi65gppplekglijoo9557k87gpob7epppigfkpppnfieopooogfgfmkkmpponppppe55fppplagfkmimnf99cmooopppppppohedjooooool",
    "fc75": "ejhejejjhcbbbdqnnqgfrpmmqqegihiebh88hcjjgcdcadpqnmfcszjiztbffcicaefe96999gkiba8eg78cuvklttepolifmrqpomnbcjqpddmptkddnmijomcdddaeoosurmcadehllgqnmodenrikqohiikpcvvuuurmb989elchgglagembkfmhlsppcvvuuurk7778ajajsqoci7i7h9i89ih8auttusmebbbfknf7hia87889988nluwmbtxzyvsnbdkoniclrvlb8878778oqppqbcikjga999hpmidtpqqflclcmdldrpleccfdafcggc9aabnlbil9ocpbocp7bdaebegcbgdggcaabcongnpcaaaaa9aafcbhdqgccdppopqqqqqjihiophgmmgipiccdpqc779ppopqqqqqh87hoqf8mm9epf778oqhbbjqqqqmeenqp98oqpgeklgfohimnpe877adhqqkccnqj87iopfbmlafpoqqqq777778ekponiinhghhopfallaemhhijq777777cpqqqnkojjkjpilemfkfmf78jq777777cqqqqpmpe77fj9a8b8abqi78pq777778bjqqoigml77mi7777777hh78jqd877achqpkddkqj87ig7777777giggiqqgcckqqqqkbbkpgddfl9d8d8danhjoqqqf889pooqqqqqmhjgiqencndnfqhaaapqhbbcpqoqqqqqnjlijqqqqqqqqqg99ap",
}


def _z(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def _decode(s):
    q = np.array(["0123456789abcdefghijklmnopqrstuvwxyz".index(c) for c in s], np.float32).reshape(-1, GW)
    return np.vstack([_z(q[i:i + GH]) for i in range(0, q.shape[0], GH)])


REFS = {k: _decode(v) for k, v in TEMPLATES.items()}


def _decode_patch(s):
    w = int(s.split(":")[0])
    q = np.array(["0123456789abcdefghijklmnopqrstuvwxyz".index(c) for c in s.split(":")[1]], np.float32).reshape(-1, w)
    return _z(q / 35 * 5 - 2.5).astype(np.float32)
FLIPS = {"id": lambda a: a, "r180": lambda a: a[::-1, ::-1], "lr": lambda a: a[:, ::-1], "ud": lambda a: a[::-1, :]}


def blue_mask(hsv):
    m = cv2.inRange(hsv, (85, 35, 40), (125, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def photo_region(hsv, blue):
    """การ์ดกระดาษ: ขอบขาวล้อมรูป -> mask ของรูปข้างใน หรือ None
    ช่องในสีขาวที่ใหญ่ (>= 6% ของภาพ) และมีพื้นฟ้าอยู่ข้างใน (กรอบเส้นขาวบนตัวบอร์ดเองเล็กกว่านี้มาก)"""
    white = ((hsv[..., 1] < 45) & (hsv[..., 2] > 150)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    for c in sorted([c for c, h in zip(cnts, hier[0]) if h[3] >= 0], key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < 0.06 * white.size:
            break
        m = np.zeros(white.shape, np.uint8)
        cv2.fillPoly(m, [cv2.convexHull(c)], 1)
        inside = (blue > 0) & (m > 0)
        if inside.mean() < 0.03 * m.mean():
            continue
        # การ์ดจริงมีบอร์ดทั้งชิ้นอยู่ข้างใน · เส้นกรอบขาวบนตัวบอร์ดล้อมได้แค่บางส่วนของพื้นฟ้าก้อนนั้น
        _, lab = cv2.connectedComponents((blue > 0).astype(np.uint8))
        ids, n_in = np.unique(lab[inside], return_counts=True)
        n_all = np.array([(lab == i).sum() for i in ids])
        if n_in.sum() / max(1, n_all.sum()) > 0.85:
            return cv2.dilate(m, np.ones((9, 9), np.uint8))
    return None


def find_board(image, box=None):
    """พื้นสีฟ้าของบอร์ด (ในรูปบนการ์ด และในกรอบของ AI) -> minAreaRect หรือ None"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    m = blue_mask(hsv)
    photo = photo_region(hsv, m)
    if photo is not None:
        m = m * photo
    if box is not None:
        h, w = m.shape
        x1, y1, x2, y2 = box
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        keep = np.zeros_like(m)
        keep[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))] = 1
        m = m * keep
    # ภาพพิมพ์ติดสีฟ้า: พื้นหลังสีเทาก็ดูฟ้านิด ๆ -> เก็บเฉพาะที่อิ่มสีใกล้ตัวบอร์ด (ครึ่งหนึ่งของสีฟ้าที่เข้มที่สุดในภาพ)
    sat = hsv[..., 1][m > 0]
    if sat.size > 50:
        m = m * (hsv[..., 1] > 0.45 * np.percentile(sat, 80)).astype(np.uint8)
    k = max(5, int(0.035 * max(m.shape)))         # ชิ้นฟ้าที่ถูกตัวอักษร/ชิ้นส่วนตัดขาด รวมเป็นบอร์ดเดียว
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((k, k), np.uint8)))
    if n < 2:
        return find_board(image) if box is not None else None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero(((lab == i) & (m > 0)).astype(np.uint8))
    if pts is None or len(pts) < 0.002 * m.size:
        return find_board(image) if box is not None else None     # กรอบของ AI ผิดที่: หาใหม่ทั้งภาพ
    return cv2.minAreaRect(cv2.convexHull(pts))


def upright(image, rect, pad=0.0):
    """หมุนให้ด้านยาวของบอร์ดเป็นแนวนอน ย่อให้บอร์ดยาว L (+ขอบ pad เท่าของ L) -> (ภาพ, ความสูงบอร์ด)"""
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h, ang = h, w, ang + 90
    s = L / max(w, 1.0)
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    M[0, 2] += L / 2 + pad * L - cx
    M[1, 2] += h * s / 2 + pad * L - cy
    size = (int(L * (1 + 2 * pad)), int(h * s + 2 * pad * L))
    return cv2.warpAffine(image, M, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE), h * s


def signature(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = (blue_mask(hsv) > 0).astype(np.float32)
    return np.vstack([_z(cv2.resize(g, (GW, GH), interpolation=cv2.INTER_AREA)),
                      _z(cv2.resize(b, (GW, GH), interpolation=cv2.INTER_AREA))])


def which_board(crop):
    """-> (ความเหมือน, แบบบอร์ด, ทางที่ต้องพลิก) ของแม่แบบที่เหมือนที่สุด"""
    s = signature(crop)
    best = (-1.0, None, "id")
    for t, ref in REFS.items():
        for fn, f in FLIPS.items():
            sc = 0.5 * float((f(s[:GH]) * ref[:GH]).mean()) + 0.5 * float((f(s[GH:]) * ref[GH:]).mean())
            best = max(best, (sc, t, fn))
    return best


class Zones:
    """ภาพบอร์ดที่หันทางเดียวกับแม่แบบ + ขอบรอบบอร์ด · zone(x0, x1, y0, y1) เป็นสัดส่วนของตัวบอร์ด (0-1, เกินได้)"""

    def __init__(self, image, rect, flip, pad=0.3):
        ext, hh = upright(image, rect, pad)
        self.img = np.ascontiguousarray(FLIPS[flip](ext))
        self.P, self.W, self.H = pad * L, float(L), hh
        hsv = cv2.cvtColor(self.img, cv2.COLOR_RGB2HSV)
        self.Hh, self.S, self.V = [hsv[..., i].astype(np.float32) for i in range(3)]
        core = self.zone(0.05, 0.95, 0.1, 0.9)
        bm = blue_mask(hsv)[core] > 0
        self.hb = float(np.median(self.Hh[core][bm])) if bm.any() else 105.0     # สีพื้นบอร์ด
        self.sb = float(np.median(self.S[core][bm])) if bm.any() else 150.0
        self.vb = float(np.median(self.V[core][bm])) if bm.any() else 128.0
        bg = np.concatenate([self.img[self.zone(0.3, 0.7, -0.25, -0.08)].reshape(-1, 3),
                             self.img[self.zone(0.3, 0.7, 1.08, 1.25)].reshape(-1, 3)]).astype(np.float32)
        self.bg = np.median(bg, 0) if len(bg) else np.array([0, 0, 0], np.float32)  # สีพื้นหลังรอบบอร์ด

    def zone(self, x0, x1, y0, y1):
        h, w = self.img.shape[:2]
        a, b = int(max(0, self.P + x0 * self.W)), int(min(w, self.P + x1 * self.W))
        c, d = int(max(0, self.P + y0 * self.H)), int(min(h, self.P + y1 * self.H))
        return slice(c, max(c + 1, d)), slice(a, max(a + 1, b))

    def frac(self, mask, z):
        m = mask[z]
        return float(m.mean()) if m.size else 0.0

    def chip(self):          # ชิป/พลาสติกดำ-เทา: ไม่ฟ้า ไม่สว่าง
        return (self.S < 0.5 * self.sb) & (self.V < 0.85 * self.vb)

    def metal(self):         # โลหะเงิน/ขาว: ไม่ฟ้า สว่างกว่าพื้นบอร์ด
        return (self.S < 0.45 * self.sb) & (self.V > 0.9 * self.vb)

    def dark(self):          # ดำ: มืดกว่าพื้นบอร์ดมาก และมืดกว่าพื้นหลัง
        bgv = float(max(self.bg))
        return (self.V < min(0.55 * self.vb, bgv - 25)) & (self.S < 0.8 * self.sb + 20)

    def not_bg(self):        # ไม่ใช่สีพื้นหลัง
        return np.linalg.norm(self.img.astype(np.float32) - self.bg, axis=2) > 45

    def light_blue(self):    # ฟ้าสว่าง (trimpot): สีเดียวกับบอร์ด แต่สว่างกว่ามาก และไม่ใช่สีขาว
        return (np.abs(self.Hh - self.hb) < 15) & (self.V > 1.25 * self.vb) & (self.S > 0.4 * self.sb)


# ตำแหน่งชิ้นส่วนบนบอร์ด (สัดส่วนของตัวบอร์ด เมื่อหันทางเดียวกับแม่แบบ: x ซ้าย-ขวา, y บน-ล่าง)
# เหมือนที่เครื่อง AOI ตรวจทีละชิ้นตามตำแหน่งในแบบวงจร: ชิ้นส่วนตรงนั้นต้องมีรูปทรงเหมือนชิ้นส่วนของบอร์ดมาตรฐาน
ZONES = {
    "front": {"grille_L": (0.13, 0.31, 0.17, 0.77), "grille_R": (0.69, 0.87, 0.17, 0.77)},
    "back": {"U3": (0.02, 0.17, 0.22, 0.82), "U2": (0.38, 0.6, 0.42, 0.82), "U1": (0.78, 0.97, 0.35, 0.75)},
    "irmod": {"pot": (0.4, 0.62, 0.45, 0.97), "led_clear": (1.03, 1.25, 0.0, 0.48), "led_black": (1.03, 1.25, 0.52, 1.0)},
    "fc75": {"usb": (-0.05, 0.22, 0.28, 0.78)},
}
PS = 0.3           # ย่อบอร์ดเหลือ 30% (ยาว 120 px) ก่อนเทียบรูปทรงชิ้นส่วน: ภาพเบลอ/พิมพ์ก็ยังเทียบได้
PARTS = {   # รูปทรงมาตรฐานของแต่ละชิ้นส่วน = ค่าเฉลี่ยจากบอร์ดปกติ 60 ตัวต่อแบบ (VisA ส่วน train) เขียนเป็น "กว้าง:ตัวอักษร"
    "front": {
        "grille_L": "22:lkhgfggghhhhggffffhloqljhgghiijjkjjihggggilnmljjkmnopqqqponmkjihijqpoprstuuvvvvutsrpnljjuuttuuuuvvvwwwwwwvtromvvutsssssstttuvwxxxwtstsrpomllmmmnnoqsuwxyxwonkhfdddeefffhilortwyyfda8778abbbccccegknruw5434689bbbcccbbbcehlpr01368aabbbbbbbccccdfjl24689aaaaaaaabbccdcdfg56789aaaaaaabbbcdeeedd67889bcddeeffeedeefgfe7789bdfghijjkjihgghhhg779beghijklmnnmlkjjjjj78adghiijkmnopponmllkk89cfhhiijkmoqqqqqomlllabeghhiiikmprsssrqnkkkbdfghhhhiknqstttsqnkiicdfgghhhiknrtuuutrnjhgcdfgghiijknqtuutsqmigfcdfgghijjkmoqrrrrplhfecdfghijjjjjlmnoppnkgeecdfghhijihhijklmmlifedcdfgghhhgggghijkkigeddcdfgggfffeffghhiigedcbcdefgfeeddeefggggedcb9cdefffedccddefffedcb86ddfgfedccbccddddcba841deggfecbbaabbbbba98400ceghfecaaaaaaaaa986100",
        "grille_R": "22:omigfgggggghhiihhhhijkkjgffgggghijklllkkkkkkfffggghikmoprrsssrqpondegijkmoqsuvwxyyyyxwuughkmoqstuvwxxyyyzzzzzzlnprstuuuuvvvuuuuvwyzzsstutttsrqqponmmnoqsuvvvutrqomkjigffedefhknpvuspmjhfddccbba999acfhsqnjfdcbbbbbbbbbaa9889nkgcbaaaaaaaabbbbbba98fda9aaa9888999aaabcccc988aa9887899aaaaabcdee679aa8779bcddddeeeeeff78aa8779cegghhijjjihhh9ab9779cfhiijjlmnnmljjaba878cfhiiiklmoppponmbb977aeghiijkmopqqqqppcb979cfhhhijknpqrrrrqqcb98adghhhiiknqsssrrrqcb99beghhhhikorttssrrqcb99ceghhiijknqsssrrqqcb99ceghijkkkloqqrqqqpcb99cegijkllkjlmnoooondb99cfhijklkjiijlmmmlkdca9behijjjjihhhijkkjidcb9begiiiihhggghiiihfcdcabdfhhhhgfffffghgfdacdbbcegghggfeeeefffdc7addcdeffffffeeddeedcb36beeeeeeeeeedddcccba914aeeefedcdddddccbba98",
    },
    "back": {
        "U3": "18:220049dfhig700000076437eiklmkc202565lkhdcfiijjifbdjnmkwvrkgggggfffglruspqolihiihgffedegiiikjhhikljhgfeccehklsrokklmkihgeeinrvwsqnkkmmljjifdfjmopljhhjlmkjkifcbcfijqoljjklkjjifdgkostusplijjijkifdhlpssnlihhjjijkiebacfijnmjiikljjkjecdgkooutpljlmkjkjfdhmqtupolijlmkjkiebcfiklmkihikljiihdbbdhkltrokjkljggfdcgmqtusqnkijkjhgfcbeilnolkhhikllkjhdbacfijqpmkkmnnnljgdfkorruspmlnooonlhegloqqmliilnooonmidbdfiiomkjknonnnmieehlooxvqljlmmmlkhfinrtstrmihijkjjhfddfhjjpnjhgghhhggfddfikjvuqlhggggffffksvurqplhfffedefediqtpl97667bda9bca56beb9000017ddcda4002444000007fhihb3000233",
        "U2": "26:68dhihhhhhhgffgggggghhhijk68eiihhhiihhgghhhhhhiihijl58fjihijkkjiiiiiiiijjjiikm56chhhikllkkjiiiiijjjjiikm45afhijllllkjiiiijjjjiiikm46bgijlmllkjiiiijjkkjjiikm57ejkkkkkjjihhhhhiijjiiikm57ejkjihhhhggfffggghhhhijk57cijihhhghgffgffggghhhhii56ckmjkmjilkhjkhiljikkikmk56dosnosomrqlprmnsolqqlpsq66ervprwrpvtotvoqvroutnswt68gtwruztsywrwxrtytrxvqvxu89gsuqtyvvzxswxrtytrxuptur9adjkilruwyvpppkmplkomijkiabccbadluxwtmheccecbddbcccabb988bjsuspjda89a88999abb999888agnolifca88987889bcc98889abdggedccb99988889bccaa9abbbbbbaaacba9a98989bccbaabcbbba9989bba9a99999bcc",
        "U1": "23:89frwojpqjmrmjqpjnrmlsu8agswojopjlqliooimqlkrt78eosmilmhjmjhllhknkjoq56ahljgijhhihgiihikjjlm458ehgfhjihhggghhijjkkk559fgffgjkjjigghikkllll559efeegklkkjhhijkllmml336beddgklkjihhiijklllk236bdbaejkiihhhhijkkkkk238eea9dijhhhhhhijkkkkj24aggcbdhigffffgghijiii238fhedeffeeddeeefggggg016eigeggdefedffdfhffhi127hokgllgimiglkgjmiinp45bntnkqpjnrlkqojorlmtu57ervontsmruoournsuoqwx56cnrmnusntwqrxtpuvpsyy668dgeglkjornpvsorrmnssbba8657aaaeghntrnlieeggikic53466678dmsrnhd9787npog73466656bnsqmga7555",
    },
    "irmod": {
        "pot": "26:jf60000000000000000699aaaagd8300000000000000489aaba9ggfdccbbbbbbbbbbcdefffffedhjkkkjjjjjjjjjjkkkkklkkkjhikllmmmmmmmlkklmmmmmmmmlkjiklmmmmmmmmljjlmmnnnnmmmkjikmmmmmmlllkjiklmmnnnnmmlkikmmmmmlkjjjhhikklnnnnnmlkjkmmmllkjihgedfijkmmnnnmlkjlmmmljjiggea8bgikllmnnmlkklmmlkihffgf96ahjjklmnnmlkklmmlkigefhhb7ckmjjkmnnmlkkmmmkigedehhb7dlmkjklmnnlkkmmljheb9acc75ahkjijklmnlklmnmkhd95454105beefiklmnlklmnmkifb7663001799cgkmnnlklmnmkigfghga104beddgkmnnmllmnmkiiilpog419knmjjklmnmllmnmlkjjmpph63cnrpmlmmnnlllmmllljjkmmg86enpnllmnnmlklmmllkjjklkgbbglmlkklnnmlklmmlkjkkllljhgillllkkmmmlkkllkjjkllmlkkkklmlllllmlkjjklkkkllkllkkkkllllmmmlkjijjkllmlkkkkkkkkklkkmmmljiijkllmmmlkkkkkkkkkkkmmmljiijkllmmllkklllllllklmmmljjj",
        "led_clear": "26:667777777777888888888999aa77777777778888888889999aabaa99988888999999999aaaabbcffedcbbaaaabbbbbbbbbbbccddlkjhgfedddddddccdddddddeeeqponlkjihhgggfeeeefffffggguutsrqpnmllkigfeefffgghiiixxxwwwutrqpnligfffffggijjjxxxxyzyxvtsqnjhgffeffghjjjuttuwyyxvutrokigfeeefghiijppoqsuvutssqokhfedddeghhhillkloqrrrrrqnkgedcccefhhhhjiiikmnoprrqnjgedcccdeggggihghikmoqrrqnjgedcccdeffffiihhilnqrssqnjhfedcccdeeffjjiiknqstttrokhgedddddeefflkkknqsuuuuspligfeddddeefgnmmnpsuvvvvtplihfeeddeefggqqpqsuvvvvuspljhgfeddeefggttsstuttttsqnkihgfeddeefgguutttsrqqppoljihfedddeeffftsrrqonmlllkjhgffeddddeeedoonmljihgggffeeddccccddccbjiihgedcccbbbbbbbaaabbbaaafffedcbaa99999999999aaaa99",
        "led_black": "26:iiiiiihhggggggghhijklmnnooiiiiihhggggggggghhijklnoophhhhggggfffffffffgghikmoppggfffffeeeeedddddeffghjmopeedddddddccccccbccdefgilnodccbbbbbbbbbbbaaabcdefilnocbaaaaaaaaaaaaa99abcefilmmcba999999999999999acdfjllkcbaa99999999999999abcgkmljbbaaaaaaaaaaaaaaaaaacglnkibbabbbbbbbbbbbbbaaaacgkligccccccccccccccccbbaacehigfdddddddddddddddccbbbbdfgfffeeeeeeeeeeeedddcccccdeffgffffffffeffeeeedddddddefghfffeffffffffeeeeeeeeeffghifeeeeefffffffffffffffghijjeeeeeeeffffffggggggghijklldeeeefffgggghhhiiiijjklmnoeffgghhhiiijjjkklllmmnopqrhhijkkklllmmmnnoooppqqrsuvklmnoooopppqqrrrsstttuvwxyopqrrrrssssttuuvvwwwxxyzzzsssttttuuuuvvwwxyyzzzzzzzztttuuuuuuvvwwxxyzzzzzzzzzz",
    },
    "fc75": {
        "usb": "32:79dfghiiijklllkkkjjjjjjjkkjkloli7afhjjkkkklllllllkkkkkkkkkjjkmli8chklllkkklllllllllkkkkkkjihilkhdfjkllkjiijkkkkkkkkkkkkjjihhhjifijklmljgefhijjjjkkkkkkkkjjihggfcklmmnlidaadefghijkkkkkkkkjigfda8klmnnlga7689abdgjklkkkkkjiheb842llmnnlga65689adgjkllkkjhgeca7400llmnnlhc98abcdfiklllkjheb9865200llmmmljfddfghhikklllkjgd98754100llmmmlkihijjkkklllllkjheba963100llmmmllkkkllllllllllkkigfec95100klmmmllllllllllllllllkkjihfc8545klmmmmmmmmmllllllllllkkkjihecbcdklmmmmmmmmmmllllllllllkkkjhfddfgklmmmmmmmmmmmlllllllllkkkjhfcbbbklmmmmmmmmmmmlllllllllkkkjhfcbb9klmmmmmmmmmmmlllllllllkkkjifdddbklmmmmmmmmmmllllllllllkkkjifdeecllmmmmmmmmmmllllllllllkkkkifddecllmmmmmmmmmmmlllllllllllkkifdddbllmmmmmmmmmmmlllllllllllkkigeeecllmmmmmmmmmmmlllllllllllkjifdeecllmmmmmmmmmmmllllllllllkkjhfcddbllmmmmmmmmmmllllllllllkkkjhfcbb9llmmmmmmmmmlllllllllllkkkjhea875llmmmmmmmmmlllllllllllkkkjhea766llmmmmmmmmmlllllllllllkkjjhfcabblmmmmmmmmmmllllllllllkkjjiigedeflmmmmmmllllllllllllllkjhggfecbcclmmmmmlkkkllllkllllllkhecba98888lmmnnnljjjkkjjjkllllljgc98765421lmmnonljiiiihghjkllllkhda9763000lmmnonljjjiihghjkllllkifdca73000lmmnnnmlkkkjiiijklllllkjhgea5000lmmnnonmmlllkkklllllllllkjhd9510klmnoooonnnmmmmmmmmmmmmmlljgdb85hjmopppppppppoooooooooonnmljhgdadgmprrssssssssssrrrrrrrrrqomjjhddgloqrssssttuuuuuuuuuttsssqnlliedeghiklmmnprstuuutttsrpooonllkhd766668bccfjmprssrqqpoligffffffc90000003558eikmnnlkjjigc8666666530000000125aefgggeddccc841111110000000001149bcccba999aa730000000000000001148bbbaa9889aa7200000000",
    },
}
PART_REFS = {t: {k: _decode_patch(v) for k, v in d.items()} for t, d in PARTS.items()}


def gray_patch(z, zone, margin=0.0):
    """ส่วน zone (+margin) ของบอร์ด เป็นภาพเทาที่ย่อแล้ว (สเกลเดียวกับแม่แบบชิ้นส่วน)"""
    x0, x1, y0, y1 = zone
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    g = cv2.cvtColor(z.img[z.zone(x0 - mx, x1 + mx, y0 - my, y1 + my)], cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = PS * L / z.W
    g = cv2.resize(g, (max(3, int(round(g.shape[1] * s))), max(3, int(round(g.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), 0.8)


def part_match(z, zone, ref):
    """รูปทรงชิ้นส่วนตรงตำแหน่งนั้น เหมือนแม่แบบแค่ไหน (-1..1) · เลื่อนหาได้ ±15% กันบอร์ดเหลื่อมนิดหน่อย"""
    big = gray_patch(z, zone, 0.15)
    if big.shape[0] < ref.shape[0] or big.shape[1] < ref.shape[1]:
        big = cv2.resize(big, (max(big.shape[1], ref.shape[1]), max(big.shape[0], ref.shape[0])))
    return float(cv2.matchTemplate(big, ref, cv2.TM_CCOEFF_NORMED).max())


def disc_score(z, x0, x1):
    """HC-SR04 หน้า: หาวงกลมในช่วง x0-x1 แล้วให้คะแนนตะแกรง (ลายถี่ + ไม่ขาวโพลน)"""
    sl = z.zone(x0, x1, 0.0, 1.0)
    g = cv2.cvtColor(z.img, cv2.COLOR_RGB2GRAY)[sl].astype(np.float32)
    if g.size < 100:
        return 0.0, 0.0
    gb = cv2.GaussianBlur(g, (5, 5), 1.5).astype(np.uint8)
    r_lo, r_hi = int(0.12 * L), int(0.21 * L)
    c = cv2.HoughCircles(gb, cv2.HOUGH_GRADIENT, dp=1.2, minDist=L, param1=80, param2=18,
                         minRadius=r_lo, maxRadius=r_hi)
    if c is None:
        cx, cy, r = g.shape[1] / 2, g.shape[0] / 2, 0.16 * L
    else:
        cx, cy, r = c[0][0]
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    inner = d < 0.55 * r
    hf = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.0))
    tex = float(hf[inner].mean()) / (float(g[inner].mean()) + 1) * 100     # ลายถี่ เทียบกับความสว่าง
    bright = float(g[inner].mean()) / (z.vb + 1)                          # ในวงสว่างแค่ไหน เทียบพื้นบอร์ด
    return tex, bright


def measure(image, box=None):
    """-> dict ของค่าที่วัดได้ (หรือ None ถ้าไม่เจอบอร์ด)"""
    rect = find_board(image, box)
    if rect is None:
        return None
    crop, _ = upright(image, rect)
    sc, kind, flip = which_board(crop)
    f = {"rect": rect, "match": sc, "type": kind, "flip": flip}
    z = Zones(image, rect, flip)
    for part, ref in PART_REFS.get(kind, {}).items():
        f["m_" + part] = part_match(z, ZONES[kind][part], ref)
    if kind == "front":
        a, b = disc_score(z, 0.0, 0.45), disc_score(z, 0.55, 1.0)
        f["tex"] = [a[0], b[0]]
        f["bright"] = [a[1], b[1]]
    elif kind == "back":
        ch = z.chip()
        f["ic"] = [z.frac(ch, z.zone(*q)) for q in ((0.02, 0.18, 0.25, 0.8), (0.38, 0.6, 0.4, 0.8), (0.78, 0.97, 0.3, 0.75))]
    elif kind == "irmod":
        f["pot"] = z.frac(z.light_blue(), z.zone(0.42, 0.6, 0.5, 0.9))
        f["led_black"] = z.frac(z.dark(), z.zone(1.03, 1.25, 0.52, 1.0))
        f["led_clear"] = z.frac(z.not_bg(), z.zone(1.03, 1.25, 0.0, 0.48))
    else:
        f["usb"] = z.frac(z.metal(), z.zone(-0.06, 0.2, 0.3, 0.75))
        f["usb_out"] = z.frac(z.not_bg(), z.zone(-0.08, -0.01, 0.3, 0.75))
    return f


def part_scores(f, kind):
    """ค่าที่วัด -> คะแนนของแต่ละชิ้น (สูง = ชิ้นอยู่) เทียบกับเกณฑ์ใน T"""
    if kind == "front":
        side = []
        for i, k in enumerate(("L", "R")):
            look = max(f["m_grille_" + k], f["tex%d" % i if "tex0" in f else "tex"][i] / 10 if "tex" in f else f["tex%d" % i] / 10)
            bright = f["bright"][i] if "bright" in f else f["bright%d" % i]
            side.append(look - 1.5 * max(0.0, bright - 1.2))
        return {"grille": min(side)}
    if kind == "back":
        col = f["ic"] if "ic" in f else [f["ic0"], f["ic1"], f["ic2"]]          # สีชิปในตำแหน่ง U3 U2 U1
        return {u: f["m_" + u] + 2 * c for u, c in zip(("U3", "U2", "U1"), col)}
    if kind == "irmod":
        return {"pot": f["pot"], "led_clear": f["m_led_clear"],
                "led_black": max(1.2 * f["led_black"], f["m_led_black"] - 0.25)}
    return {"usb": 0.5 * (f["usb"] + f["m_usb"])}


def decide(f):
    """ค่าที่วัด -> (แบบบอร์ด, ผล ok/grille/ic/ir/usb, เหตุผลสั้น ๆ)"""
    k = f["type"]
    sc = part_scores(f, k)
    missing = [p for p, v in sc.items() if v < T[p]]
    why = " ".join("%s %.2f" % (p, v) for p, v in sc.items())
    if not missing:
        return k, "ok", why
    return k, {"front": "grille", "back": "ic", "irmod": "ir", "fc75": "usb"}[k], why


def my_preprocess(image):
    return image


history = []       # ผลของภาพล่าสุด (โหมดต่อเนื่อง) — กันไฟกะพริบ


def my_filter(image, detections):
    global history
    boards = [d for d in detections if d["label"] == "board" and d["score"] >= BOARD_MIN]
    best = max(boards, key=lambda d: d["score"]) if boards else None
    f = measure(image, best["box"] if best else None)
    if best is not None and (f is None or f["match"] < MATCH_MIN):   # กรอบของ AI ครอบบอร์ดไม่ครบ: หาใหม่ทั้งภาพ เลือกที่เหมือนกว่า
        g = measure(image, None)
        if g is not None and (f is None or g["match"] > f["match"]):
            f = g
    if f is None or f["match"] < MATCH_MIN:
        history = []
        return []
    kind, res, why = decide(f)
    pts = cv2.boxPoints(f["rect"])
    box = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
    now = time.time()
    (cx, cy), _, _ = f["rect"]
    history = [h for h in history if now - h[0] < 2.0 and h[1] == kind and abs(h[3] - cx) + abs(h[4] - cy) < 40]
    history = history[-(VOTE - 1):] + [(now, kind, res, cx, cy)]
    votes = [h[2] for h in history]
    final = max(set(votes), key=votes.count)
    print(NAME[kind], final.upper(), "| match %.2f %s | %s" % (f["match"], f["flip"], why))
    return [{"label": "board", "score": best["score"] if best else 0.0, "box": box,
             "type": kind, "result": final, "why": why}]


def my_control(found, sensors):
    if not found:
        return ["LED R 0", "RGB 0 0 0"]          # ไม่เจอบอร์ด: ไฟดับ
    res = found[0]["result"]
    return ["LED R 0" if res == "ok" else "LED R 1", COLOR[res]]


def my_draw(image, found, answers):
    img = image.copy()
    t = max(2, img.shape[0] // 300)
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        color = (0, 200, 0) if d.get("result") == "ok" else (255, 40, 40)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        text = f'{NAME.get(d.get("type"), "")}: {d.get("result", "").upper()}'
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, t / 3, color, max(1, t // 2), cv2.LINE_AA)
    return img
