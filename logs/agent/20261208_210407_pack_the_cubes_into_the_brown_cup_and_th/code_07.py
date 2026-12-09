r = search("pencil sharpener", poses=["scene", "search_left", "search_right"])
print(r.get("found"), r.get("pose"), r.get("xyz_mm"), r.get("check"))
if r.get("found") and r["check"]["ok"]:
    k = pick("pencil sharpener")
    print(k)
    if k == "picked":
        print(place_in(destination_for("pencil sharpener")))
