"""Шаблон приватного модуля `probe_people.py` для експерименту з аматорами.

Справжній `probe_people.py` містить ігрові псевдоніми й ідентифікатори облікових
записів учасників P1 і P2 та назви закладів. Ці дані не публікуються (див.
розділ «Матеріали та методи» статті). Щоб запустити `probe_pair.py` і
`build_probe_tables.py` на власних даних, скопіюйте цей файл у
`probe_people.py` і заповніть значення.

Template of the private module `probe_people.py` used by the amateur
experiment. The real module holds participants' nicknames, account IDs and
venue names, which are not published.
"""
P1_SID = 0            # steamid64 учасника P1
P2_SID = 0            # steamid64 учасника P2
P1_NICK = "P1"
P2_NICK = "P2"
CLUB_A = "club_a"     # мітка місця в data/probe/demos.csv
CLUB_B = "club_b"
PEOPLE = {P1_SID: "P1", P2_SID: "P2"}
PART = {P1_NICK: "P1", P2_NICK: "P2"}   # who/played_by -> псевдонім
VERDICT = {}
