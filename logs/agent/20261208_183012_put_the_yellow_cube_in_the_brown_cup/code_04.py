print(look("scene"))
c = locate("brown cup")
print(c)
if c["found"] and c["check"]["ok"]:
    p = place_in("brown cup")
    print(p)
