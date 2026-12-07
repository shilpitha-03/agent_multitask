done = False
for pose in ["search_left", "search_right", "scene"]:
    look(pose)
    r = locate("pencil sharpener")
    print(pose, r.get("found"), r.get("xyz_mm"), r.get("yaw_deg"), r.get("check"))
    if not (r.get("found") and r["check"]["ok"]):
        continue
    p = pick("pencil sharpener")
    print(pose, p)
    if p == "picked":
        q = place_in(destination_for("pencil sharpener"))
        print(q)
        if q == "placed":
            print(verify_in("red cup", "pencil sharpener"))
        done = True
        break
    if p.startswith("already"):
        break
print(done)
