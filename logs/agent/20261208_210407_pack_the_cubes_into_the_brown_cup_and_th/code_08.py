for pose in ["search_left", "search_right", "scene"]:
    look(pose)
    r = locate("pencil sharpener")
    print(pose, r.get("found"), r.get("xyz_mm"), r.get("yaw_deg"), r.get("check"))
    if r.get("found") and r["check"]["ok"]:
        k = pick("pencil sharpener")
        print(pose, k)
        if k == "picked":
            print(place_in(destination_for("pencil sharpener")))
            break
