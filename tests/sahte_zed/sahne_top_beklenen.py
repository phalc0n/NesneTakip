"""sahne_top senaryosunun analitik doğru cevapları (hava direnci yok)."""
import math

from sahne_top import G, V0

HIZ = math.sqrt(sum(c * c for c in V0))
YATAY_HIZ = math.hypot(V0[0], V0[2])
YUKSELIS = math.degrees(math.atan2(-V0[1], YATAY_HIZ))
YATAY = math.degrees(math.atan2(V0[0], V0[2]))
UCUS = -2 * V0[1] / G
INIS = YATAY_HIZ * UCUS
