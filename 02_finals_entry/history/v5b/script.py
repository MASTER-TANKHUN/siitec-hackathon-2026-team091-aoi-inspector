import time
import numpy as np
import cv2

# ทีม 091 อะไรนะ · รอบชิง (v4 AOI)
# 1) AI (OWLv2) หากรอบบอร์ด
# 2) OpenCV หากระดาษการ์ดขอบขาว -> ปรับสมดุลแสงขาว (paper white balance) -> แก้ภาพเอียง (4-corner homography)
# 3) ค้นหาบอร์ดสีฟ้าแบบหลายสมมติฐาน (multi-hypothesis) เลือกกรอบที่เหมือน golden board (continuous blue-opponent + gray) สูงสุด
# 4) ปรับแสงไม่เท่ากันบนตัวบอร์ดด้วยระนาบ 2 มิติ (flat-field) แล้วตรวจชิ้นส่วนแต่ละจุดด้วยรูปทรง + คุณสมบัติเชิงกายภาพ
# 5) โหมดต่อเนื่อง: โหวตแบบถ่วงน้ำหนักความมั่นใจ + ค้างผลสั้น ๆ กันไฟกะพริบ

BOARD_MIN = 0.10     # คะแนน OWLv2 ขั้นต่ำของกรอบบอร์ด
L = 400              # ความยาวมาตรฐานของบอร์ด (px)
MATCH_MIN = 0.40     # ความเหมือน golden board ขั้นต่ำ (ต่ำกว่านี้ = ไม่เจอบอร์ดชัดเจน)
USE_PERSP = True   # แก้ภาพเอียงแบบ 4 มุม (homography) เมื่อเห็นขอบการ์ดชัดเจน

T = {                # เกณฑ์คะแนนแต่ละชิ้น (ต่ำกว่า = ชิ้นนั้นหาย · ตั้งจากภาพบอร์ดดี/เสีย + ภาพจำลองหน้างาน)
    "grille": 0.60,     # ตะแกรง HC-SR04 หน้า: NCC (รวมวงใน) + ลายถี่ชดเชยเบลอ - โทษแผ่นขาว (เทียบขอบขาว)
    "ic": 0.54,         # ชิป U1 U2 U3 หลัง HC-SR04: รูปทรง NCC + ตัวชิปไม่เป็นสีฟ้า (กันขาเงินด้วย V cap)
    "pot": 0.34,        # trimpot ฟ้า: สีฟ้าสว่าง (เทียบพื้นบอร์ดเฉพาะจุด) + รูปทรง NCC
    "led_clear": 0.48,  # หลอด IR ใส: รูปทรง NCC (เผื่อหลอดเอียง ±20%) + ต่างจากพื้นหลัง/ขอบแสงสะท้อน
    "led_black": 0.45,  # หลอด IR ดำ: ความมืด/ไม่เขียวเทียบพื้นหลังใกล้ตัวหลอด + รูปทรง NCC
    "usb": 0.68,        # ช่อง micro-USB FC-75/HW-168: รูปทรง NCC + กลางช่องไม่ฟ้า + ส่วนยื่นเทียบพื้นหลังข้างเคียง
}
VOTE = 5             # โหมดต่อเนื่อง: โหวตจากผลล่าสุดกี่ภาพ
HOLD_SEC = 0.7       # โหมดต่อเนื่อง: ค้างผลเดิมสั้น ๆ ถ้าภาพสั่น/เบลอ 1 เฟรม (ไม่กระทบโหมดถ่ายทีละภาพ)
BUZZ_MS = 0          # ตั้งเป็น 120 ถ้าอยากให้บัซเซอร์ดังสั้น ๆ ตอนเปลี่ยนเป็น NG

COLOR = {"ok": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}
NAME = {"front": "HC-SR04 front", "back": "HC-SR04 back", "irmod": "IR module", "fc75": "FC-75"}
AR_TRUE = {"front": 2.28, "back": 2.27, "irmod": 2.27, "fc75": 1.30}

GW, GH = 32, 12
TEMPLATES = {   # บอร์ดมาตรฐาน (golden board) แบบ continuous blue-opponent + gray = ค่ามัธยฐานของบอร์ดดี (ไม่พึ่ง threshold สีฟ้า)
    "front": "ghmjgfeb9999ahbifhigddccdcbaafabhhnnopqpoh977e9d9bebbbjnpppmfgaahhnsmnoolnqb7hdddbibcolimponsk79hlqssmmnstnq9bbcf8a9nkqrnmnsurj9hrtgdghhhmuqi676777gntidffgfkusajufbgkmnllltn776679ktgcfklmljhvfmt6filnsqkdto667799mt7ejlmqoj9thnq5fikkmmi9qncffcbeoq6fjmklkg5qimu5bijhiie5siikjfbgkt6djkhhg94sgiti5cgeda4grlommkgkjsh6efec73hrfhjti64434gsfqrrqqqqocth54323gshffdiqsmkmrpebkppooonjaeprmjlrphdfkppuyyxvvuvwqiljklipuvvvusrrrpnirwopnjhhhkrtphlklmjqsrmihgghklsqvzqhmkhijhgnpjlmnokrqhjligghfiquxsjecbbbcegfnooomrprhjecbbbcdfkswidbaabbbcdfkssttttmhdbaababccertdcaabbbbbcdissqrrqjdbaaabbbbccopcbaaabccbbcgssstushcbaaabccbccmmccabbcccbbcirqoqqnhcbabbcccbcclodcbbcccbbccillkmmigccbbcccbbccptgccbbaabccejdccbbcddccbbabbccgvsrecccccccdod9888889jdcccccccertimvjdccccisulbaaaabjsqhdccccivni",
    "back": "igcnsonjcaa9hjdhfeihifdddddddddggdbabbbbcljhikiiijkmmildb99999cedbca7chdoztv9h8bfalbxyzkeh78889collkkfmfozrw9bgglcgbuszrhnbbbbaeqmmjnka9lzvxammnmml7vvzndfnmmmnprmlkli99ozsyaghggghcvrzlcchkiklkolljifa9hzuxahhgghhdytykaceihijjpmollhaanzqv9mmmmllcwvyoadnnmmnpsoljohfdlzqwbfqmhhfcvrzrfhcfnlfifckhdeogdjhkabcbbabajflfgpb9999bfdgedfecb989chlghmhb99adcba9a9adhfdddddccccceeffeeeccbbccbbbbcfhfkrjhjjmqonmc788887ajqsssssstslenrusrsrrogeffbcbbcbfklkoqqrrrrrnrsmjjnikha9bkhiiihgnb7ahjgmmnpqpfaaa9fdiha9blkikjkklb9afgdjkklmnc9999emnja8bka9999ajc8ahlja99999c9988glnkb9ci998999hbaaimga8999ad9999iookbabh999999kc9agmg989999c9889innga7bj999999lb6bjnf999888c9999hikia8bkidfiikrcaajlfgjffjlmlhjhjcjmihlonmlmmqqhijphblmmooqosrtsrruupopohcjjcispoommnoooopqekuvuuuuvuuusppqrorutrrrrrrrrskd",
    "irmod": "cbaagpssugcccia9787ackhgjcccfggha978koqmqljjjkbccabgdpkln989lompgccfhrzuuoqmnkcba9bgbkghmbbcmpqse99iiqvuqnkhjkc987bg8heimbbcnlkna78fhbaddetrpl9322af8dagmbbcousvb68ij702ddccle7779debhehmbbbjjjida8ij8109dddmppppqpocebfmabbhgf9a47hmcbadfqkrppnmpqoeefikbbbkmkcgccnqoohomkenqmkkppofcjrodbclmh8gfiknxzztnqjrqopiopodabhjbccmkhbffhgpprqojhiopopoppogmstodccnqndoprlkwzzwgaamopooopnlnmpndcchggaoqpplgffeorrnhifffgimhhhiqrqooomoqomhffifmpogca8899bib87bnoogcgghfegfa899ga9cb98899bheeegrtsgacb99adfdbdcia9db99999afb88crttieedb9cefqmmssbadbaaaaabgcbadrtsg8aba9adfja9euonmkhgghhhgcaadrtslikja9acfi99dutsmttttttsgc98bqssmmljc9bdhrljqsddhttplrtsiebbertsgabc99afhgfhfkaaitsa6dtshc64drtshcfekkkiha889faagstd7itsgddchstticccorrrjhfhglllkprsrttsgc54csushbeekjhmneccemqqkstssssrkgddissqlkkk",
    "fc75": "ekhfjejkhccccdqnopgespmmqpegihiebi88hciifbaaacpqmmebtziizsbffcibafff97aaagjibb8fg88buvklttdoolifmsqpnmnbckppdcmptkddmlijolcdddbeoosusmdaefhklfqnnoddnrilqngiikpbvvuuurma899dmcighlahenblgmhlsopbvvuuurk7778ak9jspobj6i7h9i99ih8auttusmeaabfjne7hia87999988nluvmauxzyvsnbelonhblruka8888778oqppqacjljga999jpnhctprpfkclcldldrplebcfdafcggcaaabnkail9pbqbocp7bdaeaegcbgdggcaabcongnpbaabaaabafcbhdrgdddqnnpssssrihhipqeellefpiddeqobaa9rooqtttusf98gopd9kk9doeaaapmdaafnssskddmtnbbmqoedjjdemhikloc888acissjcclsh9agnndckjbenorsrp887889djnomihnhgghnndckjbekggijr778888borsqniniijjmghdiegemc78ir788888bnpqqojnd88egacacaccpd01pr788889cjqrojhmi00jgbaaaabbgf78ipc999bdgpphbblsi66hfbbbbbbbghgghqqgddltrsrjcdmsgddfibebebdckhjloprfabbpnopttutjggfgoekdkdkfpgcccqthdddqppstuutkikhjstttttsssgbbcr",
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
    return _z(q / 35.0 * 5.0 - 2.5).astype(np.float32)


FLIPS = {"id": lambda a: a, "r180": lambda a: a[::-1, ::-1], "lr": lambda a: a[:, ::-1], "ud": lambda a: a[::-1, :]}

ZONES = {
    "front": {"grille_L": (0.13, 0.31, 0.17, 0.77), "grille_R": (0.69, 0.87, 0.17, 0.77)},
    "back": {"U3": (0.02, 0.17, 0.22, 0.82), "U2": (0.38, 0.60, 0.42, 0.82), "U1": (0.78, 0.97, 0.35, 0.75)},
    "irmod": {"pot": (0.40, 0.62, 0.45, 0.97), "led_clear": (1.03, 1.25, 0.0, 0.48), "led_black": (1.03, 1.25, 0.52, 1.0)},
    "fc75": {"usb": (-0.05, 0.22, 0.28, 0.78)},
}
ZONES_GIN = {"L": (0.155, 0.275, 0.33, 0.75), "R": (0.725, 0.845, 0.33, 0.75)}
IC_CORES = {"U3": (0.055, 0.135, 0.27, 0.77), "U2": (0.405, 0.575, 0.52, 0.70), "U1": (0.805, 0.950, 0.45, 0.64)}
PS = 0.3
PARTS = {   # รูปทรงมาตรฐานของแต่ละชิ้นส่วน = ค่าเฉลี่ยของบอร์ดดีต่อแบบ เขียนเป็น "กว้าง:ตัวอักษร"
    "front": {
        "grille_L": "22:lkhgfggghhhhggffffhloqljhgghiijjkjjihggggilnmljjkmnopqqqponmkjihijqpoprstuuvvvvutsrpnljjuuttuuuuvvvwwwwwwvtromvvutsssssstttuvwxxxwtstsrpomllmmmnnoqsuwxyxwonkhfdddeefffhilortwyyfda8778abbbccccegknruw5434689bbbcccbbbcehlpr01368aabbbbbbbccccdfjl24689aaaaaaaabbccdcdfg56789aaaaaaabbbcdeeedd67889bcddeeffeedeefgfe7789bdfghijjkjihgghhhg779beghijklmnnmlkjjjjj78adghiijkmnopponmllkk89cfhhiijkmoqqqqqomlllabeghhiiikmprsssrqnkkkbdfghhhhiknqstttsqnkiicdfgghhhiknrtuuutrnjhgcdfgghiijknqtuutsqmigfcdfgghijjkmoqrrrrplhfecdfghijjjjjlmnoppnkgeecdfghhijihhijklmmlifedcdfgghhhgggghijkkigeddcdfgggfffeffghhiigedcbcdefgfeeddeefggggedcb9cdefffedccddefffedcb86ddfgfedccbccddddcba841deggfecbbaabbbbba98400ceghfecaaaaaaaaa986100",
        "grille_R": "22:omigfgggggghhiihhhhijkkjgffgggghijklllkkkkkkfffggghikmoprrsssrqpondegijkmoqsuvwxyyyyxwuughkmoqstuvwxxyyyzzzzzzlnprstuuuuvvvuuuuvwyzzsstutttsrqqponmmnoqsuvvvutrqomkjigffedefhknpvuspmjhfddccbba999acfhsqnjfdcbbbbbbbbbaa9889nkgcbaaaaaaaabbbbbba98fda9aaa9888999aaabcccc988aa9887899aaaaabcdee679aa8779bcddddeeeeeff78aa8779cegghhijjjihhh9ab9779cfhiijjlmnnmljjaba878cfhiiiklmoppponmbb977aeghiijkmopqqqqppcb979cfhhhijknpqrrrrqqcb98adghhhiiknqsssrrrqcb99beghhhhikorttssrrqcb99ceghhiijknqsssrrqqcb99ceghijkkkloqqrqqqpcb99cegijkllkjlmnoooondb99cfhijklkjiijlmmmlkdca9behijjjjihhhijkkjidcb9begiiiihhggghiiihfcdcabdfhhhhgfffffghgfdacdbbcegghggfeeeefffdc7addcdeffffffeeddeedcb36beeeeeeeeeedddcccba914aeeefedcdddddccbba98",
        "g_in_L": "14:468abccccca977679abcccccbb9989aaaa9aaabccc8899988889abdd889abbcccbbbcd9adefghiiigfeedeghijlmoonljhghijjkmoqrrqoniijjklnqstttsrijjjklortuvvutiijjjlosvwxwvvhiiijkotxyyxwwhhijjkotxzyxwvhhijkkmptwwvuuhhjkkjjlorssrrhhjkjihhkmoooohhiihgffhjklllhgggfeeefhijjiggfedccdefghgggfedcbbcdeffedgfecbaabccddcbgfdcbaaabbcbba",
        "g_in_R": "14:334689abbbbba933579aaabbbbbb45788999999abb667788888899ab66679abcdddccc557adghijjjjih57afikklmmnooo7afikllmnoqrssbeijkllmoqstuuegjkkllmoruvvvghjjkkklptwxwwhijjkjjlpuyyxwiijjkkkmpuxyxwiijklmmmoqtuutijklmoonlmopqqjjlmnoomkjklmnjklmmnmkihhikkiklmmlkigffghihjlllkihfeeefggikkkjhgedddeehikkjhgfdcccccijkjigfedcccbb",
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


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def blue_mask(hsv):
    m = cv2.inRange(hsv, (85, 32, 30), (128, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def apply_paper_wb(image, photo_mask, white_mask):
    """ปรับสมดุลแสงขาว (white balance) โดยใช้ขอบกระดาษขาวรอบรูปเป็นตัวอ้างอิงสีขาว"""
    ring = (cv2.dilate(photo_mask, np.ones((19, 19), np.uint8)) - cv2.dilate(photo_mask, np.ones((3, 3), np.uint8))) > 0
    ring = ring & (white_mask > 0)
    if int(ring.sum()) < 80:
        return image
    wb = np.percentile(image[ring], 75, axis=0).astype(np.float32)
    if float(wb.min()) < 40.0:
        return image
    gain = float(wb.mean()) / np.maximum(wb, 30.0)
    gain = np.clip(gain, 0.70, 1.42)
    if float(gain.max() / max(gain.min(), 1e-6)) < 1.03:
        return image
    return np.clip(image.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)


def _check_card_holes(white_orig, white_search, blue, require_touch=0.0):
    cnts, hier = cv2.findContours(white_search, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None, None
    holes = sorted([c for c, h in zip(cnts, hier[0]) if h[3] >= 0], key=cv2.contourArea, reverse=True)
    for c in holes[:5]:
        area = cv2.contourArea(c)
        if area < 0.05 * white_orig.size or area > 0.82 * white_orig.size:
            continue
        hull = cv2.convexHull(c)
        m = np.zeros(white_orig.shape, np.uint8)
        cv2.fillPoly(m, [hull], 1)
        inside = (blue > 0) & (m > 0)
        in_ratio = float(inside.mean()) / max(1e-6, float(m.mean()))
        if in_ratio < 0.025 or in_ratio > 0.65:
            continue
        if require_touch > 0:
            ring = cv2.dilate(m, np.ones((9, 9), np.uint8)) - m
            touch = float((ring & white_orig).sum()) / max(1, int(ring.sum()))
            if touch < require_touch:
                continue
        _, lab = cv2.connectedComponents((blue > 0).astype(np.uint8))
        ids, n_in = np.unique(lab[inside], return_counts=True)
        j = int(np.argmax(n_in))
        if float(n_in[j]) / max(1, int((lab == ids[j]).sum())) > 0.80:
            return m, hull
    return None, None


def photo_region(image, hsv, blue):
    """หากรอบรูปภายในการ์ดกระดาษขาว (กันเส้น silkscreen ขาวบนบอร์ด, รองรับสีเพี้ยนจัดและการ์ดชิดขอบภาพ)"""
    S, V, Hh = hsv[..., 1], hsv[..., 2], hsv[..., 0]
    w1 = ((S < 58) & (V > 125)).astype(np.uint8)
    w1 = cv2.morphologyEx(w1, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    w1_thick = cv2.morphologyEx(w1, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m, hull = _check_card_holes(w1_thick, w1_thick, blue)
    if m is not None:
        return cv2.dilate(m, np.ones((7, 7), np.uint8)), hull, w1_thick

    # แสงเหลือง/เขียวจัด: หาขอบกระดาษสว่างก่อน แล้วลอง white balance ข้างในเพื่อเช็กว่ามีบอร์ดสีฟ้าจริง
    v_hi = max(130.0, 0.70 * float(np.percentile(V, 98)))
    not_blue = ~((Hh >= 90) & (Hh <= 135) & (S > 75))
    w2 = ((S < 128) & (V > v_hi) & not_blue).astype(np.uint8)
    w2 = cv2.morphologyEx(w2, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    w2_thick = cv2.morphologyEx(w2, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, hier = cv2.findContours(w2_thick, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is not None:
        holes = sorted([c for c, h in zip(cnts, hier[0]) if h[3] >= 0], key=cv2.contourArea, reverse=True)
        for c in holes[:4]:
            area = cv2.contourArea(c)
            if area < 0.05 * w2.size or area > 0.82 * w2.size:
                continue
            hull_c = cv2.convexHull(c)
            mc = np.zeros(w2.shape, np.uint8)
            cv2.fillPoly(mc, [hull_c], 1)
            im_wb = apply_paper_wb(image, mc, w2_thick)
            blue_wb = cv2.inRange(cv2.cvtColor(im_wb, cv2.COLOR_RGB2HSV), (85, 30, 28), (132, 255, 255))
            in_ratio = float(((blue_wb > 0) & (mc > 0)).mean()) / max(1e-6, float(mc.mean()))
            if 0.022 <= in_ratio <= 0.65:
                return cv2.dilate(mc, np.ones((7, 7), np.uint8)), hull_c, w2_thick

    # การ์ดตกขอบภาพบางด้าน
    if w1_thick[0, :].any() or w1_thick[-1, :].any() or w1_thick[:, 0].any() or w1_thick[:, -1].any():
        wp = w1_thick.copy()
        wp[0, :] = wp[-1, :] = wp[:, 0] = wp[:, -1] = 1
        m, hull = _check_card_holes(w1_thick, wp, blue, require_touch=0.38)
        if m is not None:
            return cv2.dilate(m, np.ones((7, 7), np.uint8)), hull, w1_thick

    return None, None, None


def _quad_from_hull(hull):
    if hull is None:
        return None, 1.0
    perim = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.03, 0.045, 0.06):
        approx = cv2.approxPolyDP(hull, eps * perim, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None or not cv2.isContourConvex(quad.astype(np.int32)):
        return None, 1.0
    qa, ha = cv2.contourArea(quad), cv2.contourArea(hull)
    if ha < 100 or abs(qa - ha) / ha > 0.12:
        return None, 1.0
    s, d = quad.sum(1), np.diff(quad, axis=1).ravel()
    pts = np.float32([quad[np.argmin(s)], quad[np.argmin(d)], quad[np.argmax(s)], quad[np.argmax(d)]])
    for i in range(4):
        v1, v2 = pts[(i - 1) % 4] - pts[i], pts[(i + 1) % 4] - pts[i]
        if abs(float(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)) > 0.62:
            return None, 1.0
    wt = float(np.linalg.norm(pts[1] - pts[0])) + 1e-6
    wb = float(np.linalg.norm(pts[2] - pts[3])) + 1e-6
    hl = float(np.linalg.norm(pts[3] - pts[0])) + 1e-6
    hr = float(np.linalg.norm(pts[2] - pts[1])) + 1e-6
    wm, hm = 0.5 * (wt + wb), 0.5 * (hl + hr)
    ar = max(wm, hm) / max(1.0, min(wm, hm))
    if ar < 1.05 or ar > 1.75:
        return None, 1.0
    return pts, max(wt / wb, wb / wt, hl / hr, hr / hl)


def try_persp_dewarp(image, pts):
    wt = float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3]))
    ht = float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1]))
    if wt >= ht:
        dst, out_sz = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]]), (640, 480)
    else:
        dst, out_sz = np.float32([[0, 0], [480, 0], [480, 640], [0, 640]]), (480, 640)
    P = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image, P, out_sz, flags=cv2.INTER_LINEAR), P


def find_board(image, box=None, photo=None, mode="default"):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    if mode == "low_sat":
        m = cv2.inRange(hsv, (82, 18, 20), (138, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    elif mode in ("strict_blue", "clean_tight"):
        m = cv2.inRange(hsv, (92, 28, 25), (132, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    else:
        m = blue_mask(hsv)
    if photo is not None:
        m = m * photo
    if box is not None:
        h, w = m.shape
        x1, y1, x2, y2 = box
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        keep = np.zeros_like(m)
        keep[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))] = 1
        m = m * keep
    sat = hsv[..., 1][m > 0]
    if sat.size > 50:
        if mode == "strict_blue":
            p97_s = float(np.percentile(sat, 97))
            m = m * (hsv[..., 1] > max(38.0, 0.54 * p97_s)).astype(np.uint8)
            imgf = image.astype(np.float32)
            be = imgf[..., 2] - np.maximum(imgf[..., 0], 0.92 * imgf[..., 1])
            bev = be[m > 0]
            if bev.size > 50 and float(np.percentile(bev, 95)) > 18.0:
                m = m * (be > max(8.0, 0.25 * float(np.percentile(bev, 95)))).astype(np.uint8)
        elif mode == "low_sat":
            imgf = image.astype(np.float32)
            by = imgf[..., 2] - 0.5 * (imgf[..., 0] + imgf[..., 1])
            byv = by[m > 0]
            if byv.size > 50:
                p95 = float(np.percentile(byv, 95))
                if p95 > 8.0:
                    m = m * (by > max(4.0, 0.38 * p95)).astype(np.uint8)
        else:
            m = m * (hsv[..., 1] > 0.45 * np.percentile(sat, 80)).astype(np.uint8)
    # ตัดจุดรบกวนเล็กจิ๋ว (เช่น แสงสะท้อนบนหลอดใส) ก่อนเชื่อมชิ้นฟ้า
    nc, clab, cst, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
    if nc >= 2:
        max_a = int(cst[1:, cv2.CC_STAT_AREA].max())
        min_a = max(10, int(0.005 * max_a))
        keep_c = np.zeros_like(m)
        for ci in range(1, nc):
            if cst[ci, cv2.CC_STAT_AREA] >= min_a:
                keep_c[clab == ci] = 1
        m = m * keep_c
    k = max(5, int((0.022 if mode == "clean_tight" else 0.030) * max(m.shape)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((k, k), np.uint8)))
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero(((lab == i) & (m > 0)).astype(np.uint8))
    if pts is None or len(pts) < 0.0018 * m.size:
        return None
    rect = cv2.minAreaRect(cv2.convexHull(pts))
    if min(rect[1]) < 12 or max(rect[1]) < 30:
        return None
    return rect


def upright(image, rect, pad=0.0):
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h, ang = h, w, ang + 90
    s = L / max(w, 1.0)
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    M[0, 2] += L / 2 + pad * L - cx
    M[1, 2] += h * s / 2 + pad * L - cy
    size = (max(4, int(L * (1 + 2 * pad))), max(4, int(h * s + 2 * pad * L)))
    return cv2.warpAffine(image, M, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE), h * s, M


def signature(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cf = crop.astype(np.float32)
    by = cf[..., 2] - 0.5 * (cf[..., 0] + cf[..., 1])
    return np.vstack([_z(cv2.resize(g, (GW, GH), interpolation=cv2.INTER_AREA)),
                      _z(cv2.resize(by, (GW, GH), interpolation=cv2.INTER_AREA))])


def which_board(crop, ar=None):
    s = signature(crop)
    best = (-10.0, None, "id")
    for t, ref in REFS.items():
        ar_pen = 0.85 * max(0.0, abs(float(np.log(max(ar, 0.5) / AR_TRUE[t]))) - 0.18) if ar is not None else 0.0
        for fn, f in FLIPS.items():
            flip_pen = 0.04 if fn in ("lr", "ud") else 0.0
            sc = 0.5 * float((f(s[:GH]) * ref[:GH]).mean()) + 0.5 * float((f(s[GH:]) * ref[GH:]).mean()) - ar_pen - flip_pen
            best = max(best, (sc, t, fn))
    return best


class Zones:
    def __init__(self, image, rect, flip, pad=0.3):
        ext, hh, M = upright(image, rect, pad)
        self.M = M
        self.flip = flip
        self.img = np.ascontiguousarray(FLIPS[flip](ext))
        self.P, self.W, self.H = pad * L, float(L), hh
        hsv = cv2.cvtColor(self.img, cv2.COLOR_RGB2HSV)
        self.Hh, self.S, self.V = [hsv[..., i].astype(np.float32) for i in range(3)]
        imgf = self.img.astype(np.float32)
        self.be = imgf[..., 2] - np.maximum(imgf[..., 0], 0.95 * imgf[..., 1])
        core = self.zone(0.05, 0.95, 0.1, 0.9)
        bm = (blue_mask(hsv) > 0)[core]
        self.hb = float(np.median(self.Hh[core][bm])) if bm.any() else 105.0
        self.sb = float(np.median(self.S[core][bm])) if bm.any() else 150.0
        self.vb = float(np.median(self.V[core][bm])) if bm.any() else 128.0
        self.beb = float(np.median(self.be[core][bm])) if bm.any() else 60.0
        self.V_plane = self._fit_v_plane(core, bm)
        bg = np.concatenate([self.img[self.zone(0.3, 0.7, -0.25, -0.08)].reshape(-1, 3),
                             self.img[self.zone(0.3, 0.7, 1.08, 1.25)].reshape(-1, 3)]).astype(np.float32)
        self.bg = np.median(bg, 0) if len(bg) else np.array([0, 0, 0], np.float32)

    def _fit_v_plane(self, core, bm):
        if int(bm.sum()) < 80:
            return np.full_like(self.V, self.vb)
        ys, xs = core
        sub_v = self.V[ys, xs][::4, ::4]
        yy, xx = np.where(bm[::4, ::4])
        if len(yy) < 25:
            return np.full_like(self.V, self.vb)
        vv = sub_v[yy, xx]
        lo, hi = np.percentile(vv, 10), np.percentile(vv, 90)
        ok = (vv >= lo) & (vv <= hi)
        if int(ok.sum()) < 15:
            return np.full_like(self.V, self.vb)
        H, W = self.V.shape
        y_abs = (yy[ok] * 4 + ys.start).astype(np.float32) / max(1, H)
        x_abs = (xx[ok] * 4 + xs.start).astype(np.float32) / max(1, W)
        A = np.column_stack([np.ones_like(x_abs), x_abs, y_abs])
        coef, _, _, _ = np.linalg.lstsq(A, vv[ok], rcond=None)
        gy, gx = np.mgrid[0:16, 0:16].astype(np.float32) / 15.0
        small = np.clip(coef[0] + coef[1] * gx + coef[2] * gy, 0.55 * self.vb, 1.75 * self.vb).astype(np.float32)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)

    def zone(self, x0, x1, y0, y1):
        h, w = self.img.shape[:2]
        a, b = int(max(0, self.P + x0 * self.W)), int(min(w, self.P + x1 * self.W))
        c, d = int(max(0, self.P + y0 * self.H)), int(min(h, self.P + y1 * self.H))
        return slice(c, max(c + 1, d)), slice(a, max(a + 1, b))

    def to_orig_poly(self, x0, x1, y0, y1, P_inv=None):
        """แปลงกรอบสัดส่วนบนบอร์ด (x0..x1, y0..y1) กลับเป็นพิกัด 4 มุมบนภาพกล้องเดิมเพื่อวาดใน my_draw"""
        h, w = self.img.shape[:2]
        pts = np.float32([
            [self.P + x0 * self.W, self.P + y0 * self.H],
            [self.P + x1 * self.W, self.P + y0 * self.H],
            [self.P + x1 * self.W, self.P + y1 * self.H],
            [self.P + x0 * self.W, self.P + y1 * self.H],
        ])
        if self.flip in ("lr", "r180"):
            pts[:, 0] = (w - 1) - pts[:, 0]
        if self.flip in ("ud", "r180"):
            pts[:, 1] = (h - 1) - pts[:, 1]
        M_inv = cv2.invertAffineTransform(self.M)
        pts = cv2.transform(pts[None], M_inv)[0]
        if P_inv is not None:
            pts = cv2.perspectiveTransform(pts[None], P_inv)[0]
        return pts

    def frac(self, mask, z):
        m = mask[z]
        return float(m.mean()) if m.size else 0.0

    def light_blue(self):
        return (np.abs(self.Hh - self.hb) < 15) & (self.V > 1.25 * self.V_plane) & (self.S > 0.4 * self.sb)


def gray_patch(z, zone, margin=0.0):
    x0, x1, y0, y1 = zone
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    g = cv2.cvtColor(z.img[z.zone(x0 - mx, x1 + mx, y0 - my, y1 + my)], cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = PS * L / z.W
    g = cv2.resize(g, (max(3, int(round(g.shape[1] * s))), max(3, int(round(g.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), 0.8)


def part_match(z, zone, ref, margin=0.15):
    big = gray_patch(z, zone, margin)
    if big.shape[0] < ref.shape[0] or big.shape[1] < ref.shape[1]:
        big = cv2.resize(big, (max(big.shape[1], ref.shape[1]), max(big.shape[0], ref.shape[0])))
    return float(cv2.matchTemplate(big, ref, cv2.TM_CCOEFF_NORMED).max())


def disc_score(z, cx_frac):
    x0, x1 = cx_frac - 0.20, cx_frac + 0.20
    sl = z.zone(x0, x1, 0.04, 1.00)
    rgb = z.img[sl]
    if rgb.shape[0] < 20 or rgb.shape[1] < 20:
        return {"tex": 0.0, "tex_n": 0.0, "wpad": 1.0}
    g_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gn = g_raw * (z.vb / np.maximum(z.V_plane[sl], 25.0))
    nb = (z.be[sl] < max(12.0, 0.45 * z.beb)) & (z.S[sl] < 0.65 * z.sb)
    H, W = gn.shape
    cx0, cy0 = (cx_frac - x0) / (x1 - x0) * W, (0.54 - 0.04) / 0.96 * H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    R = 0.165 * z.W
    nb_near = nb & (np.hypot(xx - cx0, yy - cy0) < 1.05 * R)
    if int(nb_near.sum()) > 200:
        cx = float(np.clip(xx[nb_near].mean(), cx0 - 0.18 * R, cx0 + 0.18 * R))
        cy = float(np.clip(yy[nb_near].mean(), cy0 - 0.18 * R, cy0 + 0.18 * R))
    else:
        cx, cy = cx0, cy0
    d = np.hypot(xx - cx, yy - cy)
    inner, rim, rim_edge = d < 0.50 * R, (d >= 0.80 * R) & (d <= 1.02 * R), (d >= 0.78 * R) & (d <= 1.15 * R)
    if int(inner.sum()) < 25 or int(rim.sum()) < 25:
        return {"tex": 0.0, "tex_n": 0.0, "wpad": 1.0}
    rim_p90 = float(np.percentile(gn[rim], 90))
    wpad = (float(np.percentile(gn[inner], 50)) - z.vb) / max(20.0, rim_p90 - z.vb)
    hf = np.abs(gn - cv2.GaussianBlur(gn, (0, 0), 2.0))
    tex = float(hf[inner].mean()) / (float(gn[inner].mean()) + 1.0) * 100.0
    gx = cv2.Sobel(gn, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gn, cv2.CV_32F, 0, 1, ksize=3)
    rim_sharp = float(np.percentile(np.hypot(gx, gy)[rim_edge], 90))
    tex_n = float(hf[inner].mean()) / max(4.0, rim_sharp) * 100.0
    return {"tex": tex, "tex_n": tex_n, "wpad": wpad}


def ic_core_scores(z):
    out = []
    for name in ("U3", "U2", "U1"):
        cz = IC_CORES[name]
        best_nb = 0.0
        for dx in (-0.018, 0.0, 0.018):
            for dy in (-0.018, 0.0, 0.018):
                csl = z.zone(cz[0] + dx, cz[1] + dx, cz[2] + dy, cz[3] + dy)
                be_c, s_c, v_c, vp_c = z.be[csl], z.S[csl], z.V[csl], z.V_plane[csl]
                if be_c.size < 10:
                    continue
                ok_v = v_c < 1.25 * vp_c
                nb = 0.5 * float(np.mean((be_c < max(10.0, 0.45 * z.beb)) & ok_v)) + \
                     0.5 * float(np.mean((s_c < 0.62 * z.sb) & ok_v))
                if nb > best_nb:
                    best_nb = nb
        out.append(best_nb)
    return out


def usb_features(z):
    csl = z.zone(0.01, 0.17, 0.34, 0.71)
    be_c, s_c = z.be[csl], z.S[csl]
    usb_nb = (0.5 * float(np.mean(be_c < max(10.0, 0.45 * z.beb))) + 0.5 * float(np.mean(s_c < 0.55 * z.sb))) if be_c.size > 10 else 0.0
    flank = np.concatenate([
        z.img[z.zone(-0.065, -0.012, 0.04, 0.22)].reshape(-1, 3),
        z.img[z.zone(-0.065, -0.012, 0.80, 0.96)].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    if len(flank) > 10:
        fm = flank.max(1)
        fs = (fm - flank.min(1)) / np.maximum(fm, 1.0)
        nw = ~((fm > 190) & (fs < 0.20))
        if int(nw.sum()) >= 10:
            flank = flank[nw]
        loc_bg = np.median(flank, axis=0)
    else:
        loc_bg = z.bg
    prot = z.img[z.zone(-0.065, -0.012, 0.35, 0.70)].astype(np.float32)
    if prot.size > 10:
        dist = np.linalg.norm(prot - loc_bg[None, None, :], axis=2)
        v_diff = prot.max(2) - float(loc_bg.max())
        usb_out = float(np.mean((dist > 28.0) & (v_diff > 15.0)))
    else:
        usb_out = 0.0
    return usb_nb, usb_out


def irmod_features(z):
    flank = np.concatenate([
        z.img[z.zone(1.02, 1.24, -0.22, -0.04)].reshape(-1, 3),
        z.img[z.zone(1.02, 1.24, 1.04, 1.22)].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    if len(flank) > 10:
        fm = flank.max(1)
        fs = (fm - flank.min(1)) / np.maximum(fm, 1.0)
        nw = ~((fm > 180) & (fs < 0.22))
        if int(nw.sum()) >= 10:
            flank = flank[nw]
        loc_bg = np.median(flank, axis=0)
    else:
        loc_bg = z.bg
    bg_v = float(loc_bg.max())
    bg_g_ex = float(loc_bg[1] - 0.5 * (loc_bg[0] + loc_bg[2]))
    blk_rgb = z.img[z.zone(1.03, 1.25, 0.52, 1.00)].astype(np.float32)
    if blk_rgb.size > 10:
        blk_v = blk_rgb.max(2)
        dark_rel = (blk_v < min(0.68 * bg_v, 0.75 * z.vb)) | ((bg_v - blk_v) > 22.0)
        dist_bg = np.linalg.norm(blk_rgb - loc_bg[None, None, :], axis=2) > 28.0
        if bg_g_ex > 15.0:
            non_green = (blk_rgb[..., 1] - 0.5 * (blk_rgb[..., 0] + blk_rgb[..., 2])) < 0.45 * bg_g_ex
            led_blk_col = float(np.mean(dark_rel & (dist_bg | non_green)))
        else:
            led_blk_col = float(np.mean(dark_rel & dist_bg))
    else:
        led_blk_col = 0.0
    clr_sl = z.zone(1.03, 1.25, 0.00, 0.48)
    clr_rgb = z.img[clr_sl].astype(np.float32)
    if clr_rgb.size > 10:
        clr_dist = float(np.mean(np.linalg.norm(clr_rgb - loc_bg[None, None, :], axis=2) > 25.0))
        cg = cv2.cvtColor(z.img[clr_sl], cv2.COLOR_RGB2GRAY).astype(np.float32)
        clr_edge = float(np.percentile(np.hypot(cv2.Sobel(cg, cv2.CV_32F, 1, 0, ksize=3),
                                                cv2.Sobel(cg, cv2.CV_32F, 0, 1, ksize=3)), 90)) / max(30.0, z.vb)
    else:
        clr_dist, clr_edge = 0.0, 0.0
    m_clr = part_match(z, (1.03, 1.25, 0.0, 0.48), PART_REFS["irmod"]["led_clear"], margin=0.20)
    m_blk = part_match(z, (1.03, 1.25, 0.52, 1.0), PART_REFS["irmod"]["led_black"], margin=0.20)
    pot_sl = z.zone(0.42, 0.60, 0.50, 0.90)
    pot_lb = max(
        z.frac(z.light_blue(), pot_sl),
        float(np.mean((np.abs(z.Hh[pot_sl] - z.hb) < 18) & (z.V[pot_sl] > 1.15 * z.V_plane[pot_sl]) & (z.S[pot_sl] > 0.32 * z.sb)))
    )
    return {"pot_lb": pot_lb, "led_blk_col": led_blk_col, "clr_dist": clr_dist, "clr_edge": clr_edge, "m_clr": m_clr, "m_blk": m_blk}


def measure(image, detections=()):
    if image is None or image.ndim != 3 or min(image.shape[:2]) < 40:
        return None
    boards = [d for d in detections if d.get("label") == "board" and d.get("score", 0.0) >= BOARD_MIN]
    boards.sort(key=lambda d: -d["score"])
    best_box = boards[0]["box"] if boards else None

    hsv0 = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    bm0 = blue_mask(hsv0)
    photo, hull, white_m = photo_region(image, hsv0, bm0)
    work_img = apply_paper_wb(image, photo, white_m) if (photo is not None and white_m is not None) else image

    def eval_cand(img_c, rect_c, P_inv=None):
        if rect_c is None:
            return None
        w, h = sorted(rect_c[1], reverse=True)
        crop, _, _ = upright(img_c, rect_c)
        sc, kind, fl = which_board(crop, ar=w / max(1.0, h))
        return (sc, kind, fl, rect_c, img_c, P_inv)

    best = eval_cand(work_img, find_board(work_img, best_box, photo=photo, mode="default"))
    if best is None or best[0] < 0.74:
        cands = [best] if best is not None else []
        cands.append(eval_cand(work_img, find_board(work_img, best_box, photo=photo, mode="strict_blue")))
        cands.append(eval_cand(work_img, find_board(work_img, best_box, photo=photo, mode="clean_tight")))
        cands.append(eval_cand(work_img, find_board(work_img, best_box, photo=photo, mode="low_sat")))
        if best_box is not None:
            cands.append(eval_cand(work_img, find_board(work_img, None, photo=photo, mode="default")))
            cands.append(eval_cand(work_img, find_board(work_img, None, photo=photo, mode="strict_blue")))
        used = [best_box] if best_box is not None else []
        for d in boards[1:]:
            if len(used) >= 3:
                break
            if all(_iou(d["box"], ub) < 0.5 for ub in used):
                used.append(d["box"])
                cands.append(eval_cand(work_img, find_board(work_img, d["box"], photo=photo, mode="default")))
        if photo is not None:
            cands.append(eval_cand(work_img, find_board(work_img, best_box, photo=None, mode="strict_blue")))
            if best_box is not None:
                cands.append(eval_cand(work_img, find_board(work_img, None, photo=None, mode="default")))
        if work_img is not image and (best is None or best[0] < 0.55):
            cands.append(eval_cand(image, find_board(image, best_box, photo=photo, mode="default")))
            cands.append(eval_cand(image, find_board(image, best_box, photo=photo, mode="low_sat")))
        cands = [c for c in cands if c is not None]
        best = max(cands, key=lambda c: c[0]) if cands else None

    if USE_PERSP and hull is not None:
        pts, skew = _quad_from_hull(hull)
        if pts is not None and (best is None or best[0] < 0.80 or skew > 1.045):
            dw, P = try_persp_dewarp(work_img, pts)
            P_inv = np.linalg.inv(P)
            for md in ("default", "strict_blue"):
                cd = eval_cand(dw, find_board(dw, None, photo=None, mode=md), P_inv=P_inv)
                if cd is not None and (best is None or cd[0] > best[0] + 0.01):
                    best = cd
            if best is None or best[0] < 0.65:
                cd = eval_cand(dw, find_board(dw, None, photo=None, mode="low_sat"), P_inv=P_inv)
                if cd is not None and (best is None or cd[0] > best[0] + 0.01):
                    best = cd

    if best is None:
        return None
    sc, kind, flip, rect, use_img, P_inv = best
    z = Zones(use_img, rect, flip)
    f = {"rect": rect, "match": sc, "type": kind, "flip": flip, "P_inv": P_inv,
         "board_poly": z.to_orig_poly(0.0, 1.0, 0.0, 1.0, P_inv),
         "board_px": float(max(rect[1]))}

    for part in ZONES[kind]:
        f["m_" + part] = part_match(z, ZONES[kind][part], PART_REFS[kind][part])

    part_polys = {}
    if kind == "front":
        f["g2_L"], f["g2_R"] = disc_score(z, 0.215), disc_score(z, 0.785)
        f["m_gin_L"] = part_match(z, ZONES_GIN["L"], PART_REFS["front"]["g_in_L"])
        f["m_gin_R"] = part_match(z, ZONES_GIN["R"], PART_REFS["front"]["g_in_R"])
        for sn in ("L", "R"):
            part_polys["grille_" + sn] = z.to_orig_poly(*ZONES["front"]["grille_" + sn], P_inv)
    elif kind == "back":
        f["ic_nb"] = ic_core_scores(z)
        for nm in ("U3", "U2", "U1"):
            part_polys[nm] = z.to_orig_poly(*ZONES["back"][nm], P_inv)
    elif kind == "irmod":
        f["ir2"] = irmod_features(z)
        for nm in ("pot", "led_clear", "led_black"):
            part_polys[nm] = z.to_orig_poly(*ZONES["irmod"][nm], P_inv)
    else:
        f["usb_nb"], f["usb_loc_out"] = usb_features(z)
        part_polys["usb"] = z.to_orig_poly(*ZONES["fc75"]["usb"], P_inv)
    f["part_polys"] = part_polys
    return f


def part_scores(f, kind):
    if kind == "front":
        per = {}
        for sn in ("L", "R"):
            g2 = f["g2_" + sn]
            mu = 0.50 * f["m_grille_" + sn] + 0.50 * f["m_gin_" + sn]
            look = max(mu, min(1.0, g2["tex"] / 9.0), min(0.95, g2["tex_n"] / 5.5))
            per["grille_" + sn] = look - 2.2 * max(0.0, g2["wpad"] - 0.54)
        return {"grille": min(per.values())}, per
    if kind == "back":
        per = {nm: 0.55 * f["m_" + nm] + 0.45 * f["ic_nb"][i] for i, nm in enumerate(("U3", "U2", "U1"))}
        return {"ic": min(per.values())}, per
    if kind == "irmod":
        ir2 = f["ir2"]
        sc = {
            "pot": 0.55 * ir2["pot_lb"] + 0.45 * f["m_pot"],
            "led_clear": max(ir2["m_clr"], 0.6 * ir2["clr_dist"] + 0.3 * min(1.0, ir2["clr_edge"])),
            "led_black": max(1.1 * ir2["led_blk_col"], ir2["m_blk"] - 0.18, 0.55 * ir2["led_blk_col"] + 0.45 * ir2["m_blk"]),
        }
        return sc, sc
    sc = {"usb": 0.45 * f["m_usb"] + 0.35 * f["usb_nb"] + 0.35 * f["usb_loc_out"]}
    return sc, sc


def decide(f):
    k = f["type"]
    sc, per = part_scores(f, k)
    missing = [p for p, v in sc.items() if v < T[p]]
    # รายชิ้นที่หายเพื่อวาดกรอบใน my_draw
    thr_map = {"grille_L": T["grille"], "grille_R": T["grille"], "U1": T["ic"], "U2": T["ic"], "U3": T["ic"],
               "pot": T["pot"], "led_clear": T["led_clear"], "led_black": T["led_black"], "usb": T["usb"]}
    miss_parts = [p for p, v in per.items() if v < thr_map[p]]
    why = " ".join(f"{p} {v:.2f}" for p, v in sc.items())
    if not missing:
        return k, "ok", why, per, miss_parts
    return k, {"front": "grille", "back": "ic", "irmod": "ir", "fc75": "usb"}[k], why, per, miss_parts


CAST_MIN = 1.25     # แสงสี: ถ้าช่องสีสว่างสุด/มืดสุด (ของจุดสว่าง) ต่างกันเกินนี้ = มีแสงสีรบกวน -> ปรับให้กระดาษกลับเป็นขาว


def light_fix(image):
    """แสงสีรบกวน (หลอด RGB): ยืดแต่ละช่องสีให้จุดสว่างสุดของภาพ (ขอบกระดาษ) กลับเป็นสีขาว (white patch)
    ภาพแสงปกติ (สีเพี้ยนน้อยกว่า CAST_MIN) ส่งคืนภาพเดิมทุกพิกเซล"""
    small = image[::4, ::4].reshape(-1, 3).astype(np.float32)
    lum = small.sum(1)
    top = small[lum >= np.percentile(lum, 97)]          # จุดสว่างที่สุด 3% = กระดาษขาวใต้แสงสี
    ref = np.maximum(top.mean(0), 1.0)
    if ref.max() / ref.min() < CAST_MIN:
        return image
    gain = np.minimum(ref.max() / ref, 6.0)             # จำกัดการขยาย กันสัญญาณรบกวนในช่องสีที่มืดมาก
    return np.clip(image.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)


def pick_view(image, detections):
    """ดูภาพ 2 แบบ: ภาพเดิม กับภาพที่แก้แสงสีแล้ว (ถ้ามีแสงสี) -> ชิ้นส่วนนับว่า "มี" ก็ต่อเมื่อทั้งสองภาพเห็นตรงกัน
    (หลักแบบเครื่องตรวจในโรงงาน: ภาพไหนเห็นว่าหาย = หาย) · ภาพเดิมหาบอร์ดไม่เจอแต่ภาพที่แก้แล้วเจอ = ใช้ภาพที่แก้แล้ว"""
    fixed = light_fix(image)
    views = [image] if fixed is image else [image, fixed]
    good = []
    for v in views:
        f = measure(v, detections)
        if f is not None and f["match"] >= MATCH_MIN:
            f["_decided"] = decide(f)
            good.append(f)
    if not good:
        return None
    ng = [f for f in good if f["_decided"][1] != "ok"]
    pool = ng if ng else good
    return max(pool, key=lambda f: f["match"])


def my_preprocess(image):
    return light_fix(image)


history = []          # (t, kind, res, cx, cy, weight)
_last_good = None     # (t, found_list) สำหรับค้างผลสั้น ๆ โหมดต่อเนื่อง
_last_res = None


def my_filter(image, detections):
    global history, _last_good
    now = time.time()
    f = pick_view(image, detections)
    if f is None or f["match"] < MATCH_MIN:
        if history and _last_good is not None and (now - _last_good[0]) < HOLD_SEC:
            return _last_good[1]
        history = []
        _last_good = None
        return []
    kind, res, why, per, miss_parts = f["_decided"]
    h, w = image.shape[:2]
    poly = f["board_poly"]
    box = [float(np.clip(poly[:, 0].min(), 0, w)), float(np.clip(poly[:, 1].min(), 0, h)),
           float(np.clip(poly[:, 0].max(), 0, w)), float(np.clip(poly[:, 1].max(), 0, h))]
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    wt = max(0.2, float(f["match"]))
    history = [x for x in history if now - x[0] < 2.0 and x[1] == kind and abs(x[3] - cx) + abs(x[4] - cy) < 50]
    history = history[-(VOTE - 1):] + [(now, kind, res, cx, cy, wt)]
    scores = {}
    for x in history:
        scores[x[2]] = scores.get(x[2], 0.0) + x[5]
    final = max(scores, key=scores.get)
    boards = [d for d in detections if d.get("label") == "board"]
    bscore = max((d["score"] for d in boards), default=0.0)
    print(f'{NAME[kind]} {final.upper()} | match {f["match"]:.2f} {f["flip"]} | {why}')
    out = [{"label": "board", "score": bscore, "box": box, "type": kind, "result": final,
            "why": why, "match": float(f["match"]), "board_poly": poly.tolist(),
            "part_polys": {p: v.tolist() for p, v in f["part_polys"].items()},
            "part_vals": per, "miss_parts": miss_parts, "board_px": f["board_px"]}]
    _last_good = (now, out)
    return out


def my_control(found, sensors):
    global _last_res
    if not found:
        _last_res = None
        return ["LED R 0", "RGB 0 0 0"]
    res = found[0]["result"]
    cmds = ["LED R 0" if res == "ok" else "LED R 1", COLOR[res]]
    if BUZZ_MS > 0 and res != "ok" and _last_res != res:
        cmds.append(f"BUZZ {int(BUZZ_MS)}")
    _last_res = res
    return cmds


def my_draw(image, found, answers):
    img = image.copy()
    H, W = img.shape[:2]
    t = max(2, H // 260)
    for d in found:
        res = d.get("result", "")
        ok = (res == "ok")
        col = (0, 220, 70) if ok else (255, 45, 45)
        poly = d.get("board_poly")
        if poly is not None:
            cv2.polylines(img, [np.int32(poly)], True, col, t, cv2.LINE_AA)
        else:
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
        miss = set(d.get("miss_parts", []))
        for pname, ppoly in d.get("part_polys", {}).items():
            pts = np.int32(ppoly)
            is_m = pname in miss
            pc = (255, 220, 0) if is_m else (60, 220, 120)
            cv2.polylines(img, [pts], True, pc, t if is_m else max(1, t - 1), cv2.LINE_AA)
            if is_m:
                px, py = int(pts[:, 0].min()), max(18, int(pts[:, 1].min()) - 4)
                cv2.putText(img, f"{pname} MISS", (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, f"{pname} MISS", (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 40), 1, cv2.LINE_AA)
        # แถบสถานะด้านบนของภาพ (AOI HUD)
        label = f'{NAME.get(d.get("type"), "")} : {res.upper()}  (match {d.get("match", 0)*100:.0f}%)'
        cv2.rectangle(img, (0, 0), (W, 30), (20, 24, 30), -1)
        cv2.circle(img, (16, 15), 7, col, -1)
        cv2.putText(img, label, (30, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        if d.get("board_px", 999) < 130:
            cv2.putText(img, "MOVE CLOSER", (W - 140, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 210, 40), 1, cv2.LINE_AA)
    return img
