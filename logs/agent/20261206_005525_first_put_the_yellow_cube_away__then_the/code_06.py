try:
    print(look("scene"))
except Exception as e:
    print("err", e)
    try:
        print(look("search_centre"))
    except Exception as e2:
        print("err2", e2)
