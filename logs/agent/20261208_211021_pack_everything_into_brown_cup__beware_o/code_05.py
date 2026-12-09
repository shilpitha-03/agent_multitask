look("home_look")
res = pick("pencil sharpener", into="brown cup")
print(res)
if res == "picked":
    print(place_in("brown cup"))
    print(verify_in("brown cup", "pencil sharpener"))
