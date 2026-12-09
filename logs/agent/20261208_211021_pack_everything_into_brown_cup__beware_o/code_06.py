look("search_right")
r = locate("pencil sharpener")
print(r["found"], r.get("xyz_mm"), r.get("check"))
if r["found"] and r["check"]["ok"]:
    res = pick("pencil sharpener", into="brown cup")
    print(res)
    if res == "picked":
        print(place_in("brown cup"))
        print(verify_in("brown cup", "pencil sharpener"))
