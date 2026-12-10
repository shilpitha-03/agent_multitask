s = search("red cube")
print(s.get("found"), s.get("xyz_mm"), s.get("check"), s.get("pose"))
r = pick("red cube")
print(r)
if r == "picked":
    p = place_in("brown cup")
    print(p)
    if p == "placed":
        print(verify_in("brown cup", "red cube"))
