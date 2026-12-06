from litellm import completion

response = completion(
    model="gemini/gemini-2.5-flash",
    api_base="https://gemini.vocareum.com",
    messages=[
        {
            "role": "user",
            "content": "Explain machine learning in one sentence."
        }
    ],
)

print(response.choices[0].message.content)