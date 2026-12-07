r = search("pencil sharpener", poses=["scene", "search_left", "search_right"])
print(r.get("found"), r.get("pose"), r.get("xyz_mm"), r.get("yaw_deg"), r.get("check"))
if r.get("found") and r["check"]["ok"]:
    p = pick("pencil sharpener")
    print(p)
    if p == "picked":
        q = place_in(destination_for("pencil sharpener"))
        print(q)
        if q == "placed":
            print(verify_in("red cup", "pencil sharpener"))
