from graph import graph


queries = [
   "Kal ka mausam kaisa rahega aur tomato ko kab plant kiya jata hai?"]


for query in queries:

    state = {
        "user_input": query
    }

    result = graph.invoke(state)

