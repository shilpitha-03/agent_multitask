print(look("verify_brown_cup"))
c = locate("brown cup")
print(c)
if c["found"] and c["check"]["ok"]:
    print(place_in("brown cup"))
