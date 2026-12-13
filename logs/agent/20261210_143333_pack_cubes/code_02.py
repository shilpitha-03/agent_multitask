res = pick("red cube")
print(res)
if res == "picked":
    p = place_in(destination_for("red cube"))
    print(p)
    if p == "placed":
        print(verify_in("brown cup", "red cube"))
