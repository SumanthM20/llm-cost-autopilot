"""Synthetic labeled dataset for prompt complexity classification.

Tier 1 = simple, Tier 2 = moderate, Tier 3 = complex (matches QualityTier).
"""

# --- Tier 1: Simple (60) ---------------------------------------------------

_TIER1_GRAMMAR = [
    "Fix the grammar in this sentence: 'She dont like going to the store.'",
    "Correct the typo: 'Recieve your package tommorow.'",
    "Fix this sentence: 'Their going too the park later.'",
    "Correct the spelling: 'Definately the best resturant in town.'",
    "Fix the grammar: 'He have three cats and a dog.'",
    "Correct this typo: 'I seperated the clothes into two pile.'",
    "Fix the sentence: 'Between you and I, this is a good idea.'",
    "Correct the spelling error: 'The wether today is beautifull.'",
    "Fix the grammar: 'Me and him went to the store yesterday.'",
    "Correct this sentence: 'Its a nice day outside isnt it.'",
    "Fix the typo: 'The acomodation was comfterable and clean.'",
    "Correct the grammar: 'She don't want none of that cake.'",
    "Fix this sentence: 'There going to be late for they're meeting.'",
    "Correct the spelling: 'I recieved a notifcation about my acount.'",
    "Fix the grammar: 'Neither of the boys are ready yet.'",
]

_TIER1_TRANSLATE = [
    "Translate 'good morning' into Spanish.",
    "Translate 'thank you very much' into French.",
    "Translate 'where is the bathroom' into German.",
    "Translate 'I love you' into Italian.",
    "Translate 'how much does this cost' into Japanese.",
    "Translate 'see you tomorrow' into Portuguese.",
    "Translate 'happy birthday' into Mandarin Chinese.",
    "Translate 'nice to meet you' into Korean.",
    "Translate 'good night' into Russian.",
    "Translate 'excuse me' into Dutch.",
    "Translate the word 'friend' into Swahili.",
    "Translate 'welcome' into Hindi.",
    "Translate 'cheers' into Greek.",
    "Translate 'I am hungry' into Arabic.",
    "Translate 'congratulations' into Polish.",
]

_TIER1_KV_EXTRACT = [
    "Extract the phone number from this text: 'Call me at 555-234-1122 anytime.'",
    "Extract the email address from: 'Reach out to sam.jones@example.com for details.'",
    "Extract the price from this listing: 'Wireless mouse, $19.99, free shipping.'",
    "Extract the date from this sentence: 'The meeting is scheduled for March 3, 2026.'",
    "Extract the city name from: 'Our new office opens in Austin next spring.'",
    "Extract the product name from: 'The UltraBrew 3000 coffee maker is on sale.'",
    "Extract the order number from: 'Your order #A28841 has shipped.'",
    "Extract the username from: 'User @coderjane42 posted a new comment.'",
    "Extract the zip code from this address: '221B Baker Street, London, NW1 6XE.'",
    "Extract the temperature from: 'It reached 88 degrees Fahrenheit today.'",
]

_TIER1_JSON_FORMAT = [
    "Convert this into JSON format: name John, age 30, city Boston.",
    "Convert this into JSON: title 'Inventory List', item 'Pencil', quantity 12.",
    "Format this as JSON: color red, size medium, in stock true.",
    "Convert to JSON: product laptop, price 899, brand Dell.",
    "Format as JSON: username alice99, active true, role admin.",
    "Convert this data to JSON: day Monday, temperature 72, condition sunny.",
    "Format this as JSON: book 'Dune', author 'Frank Herbert', year 1965.",
    "Convert to JSON format: id 42, status pending, priority low.",
    "Format as JSON: country Japan, capital Tokyo, population 125000000.",
    "Convert this into JSON: pet dog, name Rex, age 4.",
]

_TIER1_FACTUAL = [
    "What is the capital of France?",
    "What is the boiling point of water in Celsius?",
    "Who wrote 'Romeo and Juliet'?",
    "What is the largest planet in our solar system?",
    "How many continents are there?",
    "What year did World War II end?",
    "What is the chemical symbol for gold?",
    "How many days are in a leap year?",
    "What is the tallest mountain in the world?",
    "Who painted the Mona Lisa?",
]

TIER1 = _TIER1_GRAMMAR + _TIER1_TRANSLATE + _TIER1_KV_EXTRACT + _TIER1_JSON_FORMAT + _TIER1_FACTUAL

# --- Tier 2: Moderate (60) --------------------------------------------------

_TIER2_SUMMARIZE = [
    "Summarize the following paragraph in two sentences: 'The company reported record "
    "quarterly revenue driven by strong growth in its cloud division. However, rising "
    "operating costs and increased competition led analysts to lower their long-term "
    "profit forecasts despite the strong top-line numbers.'",
    "Summarize this article in a short paragraph: 'Researchers discovered a new species "
    "of frog in the Amazon rainforest. The species is notable for its bright coloration "
    "and unusual mating call, which differs significantly from related species in the "
    "same genus.'",
    "Summarize the key points of this meeting transcript in three bullet points covering "
    "budget, timeline, and staffing decisions discussed by the team.",
    "Summarize this product review, highlighting the main pros and cons mentioned by "
    "the customer regarding battery life, build quality, and price.",
    "Summarize this news report about the city council's vote on the new zoning "
    "ordinance, including the vote count and next steps.",
    "Summarize the plot of this short story in under 100 words, preserving the main "
    "conflict and resolution.",
    "Summarize this customer support conversation, noting the issue reported and the "
    "resolution offered by the agent.",
    "Summarize the findings section of this research abstract in plain language for a "
    "general audience.",
    "Summarize this quarterly earnings call transcript, focusing on guidance for next "
    "quarter.",
    "Summarize the main arguments made in this opinion piece about remote work policies.",
    "Summarize this legal notice in simple terms a non-lawyer could understand.",
    "Summarize this product changelog into a short list of the most user-facing changes.",
    "Summarize the main disagreement between the two speakers in this debate transcript.",
    "Summarize this travel itinerary into a day-by-day overview.",
    "Summarize the key takeaways from this employee handbook excerpt on vacation policy.",
]

_TIER2_CLASSIFY = [
    "Classify this support ticket into billing, technical, or account category: "
    "'I was charged twice for my subscription this month.'",
    "Classify this email as spam, promotional, or personal: 'Hey, are we still on "
    "for lunch tomorrow?'",
    "Classify this news headline into politics, sports, or entertainment: "
    "'City council approves new stadium funding plan.'",
    "Classify this product review as positive, neutral, or negative: 'It works fine "
    "but nothing special for the price.'",
    "Classify this customer message into refund request, complaint, or general "
    "inquiry: 'Can you tell me your store hours on weekends?'",
    "Classify this document into invoice, contract, or memo based on its content and "
    "structure.",
    "Classify this tweet into weather, traffic, or breaking news category.",
    "Classify this job posting into engineering, marketing, or sales department.",
    "Classify this support ticket priority as low, medium, or high based on the "
    "described impact.",
    "Classify this recipe into breakfast, lunch, or dinner category.",
]

_TIER2_SENTIMENT = [
    "Analyze the sentiment of this review and explain why: 'The staff were friendly "
    "but the room smelled musty and the Wi-Fi barely worked.'",
    "Analyze the sentiment of this tweet and justify your reasoning: 'Finally got my "
    "package after three weeks of waiting, not impressed.'",
    "Analyze the sentiment of this customer feedback and explain the reasoning behind "
    "your classification: 'Great product, terrible customer service experience.'",
    "Analyze the sentiment of this restaurant review with rationale: 'Best pasta I've "
    "had in years, will definitely come back.'",
    "Analyze the sentiment of this app store comment and explain your reasoning: "
    "'Crashes constantly but the design is beautiful.'",
    "Analyze the sentiment of this survey response and explain why: 'Onboarding was "
    "confusing but support fixed it quickly.'",
    "Analyze the sentiment of this employee feedback with justification: 'Management "
    "listens but pay hasn't kept up with inflation.'",
    "Analyze the sentiment of this social media comment and explain the reasoning: "
    "'Not sure how I feel about this update yet.'",
    "Analyze the sentiment of this product review and justify it: 'Shipping was fast, "
    "packaging was damaged though.'",
    "Analyze the sentiment of this call transcript excerpt with reasoning: 'I "
    "appreciate the discount but I'm still frustrated by the delay.'",
]

_TIER2_QUERY_REWRITE = [
    "Rewrite this search query to be more specific: 'best laptop'.",
    "Rewrite this search query for better results: 'weather'.",
    "Rewrite this vague query into a more targeted one: 'cheap flights'.",
    "Rewrite this search query to include relevant filters: 'running shoes'.",
    "Rewrite this ambiguous query for a legal database: 'contract law'.",
    "Rewrite this search query to narrow down results: 'python error'.",
    "Rewrite this e-commerce search query to be more precise: 'gift for mom'.",
    "Rewrite this query for a medical search engine: 'headache causes'.",
    "Rewrite this internal knowledge-base query to be clearer: 'vpn not working'.",
    "Rewrite this recipe search query to specify dietary constraints: 'pasta dinner'.",
]

_TIER2_PYTHON = [
    "Write a Python function that reverses a string.",
    "Write a Python function that checks if a number is prime.",
    "Write a Python function that removes duplicates from a list.",
    "Write a Python function that counts word frequency in a sentence.",
    "Write a Python function that converts Celsius to Fahrenheit.",
    "Write a Python function that flattens a nested list one level deep.",
    "Write a Python function that reads a CSV file and returns a list of dicts.",
    "Write a Python function that validates whether a string is a valid email format.",
    "Write a Python function that returns the Fibonacci sequence up to n terms.",
    "Write a Python function that sorts a list of dictionaries by a given key.",
    "Write a Python function that merges two sorted lists into one sorted list.",
    "Write a Python function that finds the most common element in a list.",
    "Write a Python function that computes the factorial of a number recursively.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Write a Python function that converts a list of tuples into a dictionary.",
]

TIER2 = _TIER2_SUMMARIZE + _TIER2_CLASSIFY + _TIER2_SENTIMENT + _TIER2_QUERY_REWRITE + _TIER2_PYTHON

# --- Tier 3: Complex (60) ----------------------------------------------------

_TIER3_MATH_PROOF = [
    "Prove by induction that the sum of the first n positive integers equals "
    "n(n+1)/2, showing the base case and inductive step in detail.",
    "Prove that the square root of 2 is irrational, using a proof by contradiction.",
    "Derive the quadratic formula from the general form ax^2 + bx + c = 0, showing "
    "every algebraic step.",
    "Prove that there are infinitely many prime numbers, using Euclid's classical "
    "argument.",
    "Prove by induction that every binary tree with n nodes has exactly n-1 edges.",
    "Derive the formula for the sum of an infinite geometric series and state the "
    "convergence condition with proof.",
    "Prove that the sum of two even numbers is always even, generalizing the "
    "argument to any two numbers with the same parity.",
    "Calculate and prove the closed-form solution to the recurrence relation "
    "T(n) = 2T(n/2) + n using the substitution method.",
    "Prove that a connected graph with n vertices and exactly n-1 edges must be a "
    "tree, addressing both directions of the equivalence.",
    "Derive and prove the formula for the area of a circle using integral calculus "
    "starting from the definition of a circle.",
    "Prove that the product of any three consecutive integers is divisible by 6, "
    "with a full step-by-step argument.",
    "Optimize and prove the correctness of an algorithm that finds the shortest "
    "path in a weighted graph with no negative edges, deriving its time complexity.",
]

_TIER3_SYSTEM_DESIGN = [
    "Design a scalable architecture for a real-time chat application that must "
    "support 10 million concurrent users with sub-100ms message delivery latency.",
    "Design a fault-tolerant architecture for a global payment processing system "
    "that must guarantee exactly-once transaction semantics across multiple regions.",
    "Design a distributed rate-limiting system that works consistently across "
    "hundreds of stateless API gateway instances behind a load balancer.",
    "Design a data pipeline architecture for ingesting and processing 5 terabytes "
    "of clickstream events per day with near-real-time analytics requirements.",
    "Design a multi-tenant SaaS architecture with strict data isolation "
    "requirements between tenants, including database sharding strategy.",
    "Design a video streaming platform's backend architecture that must support "
    "adaptive bitrate streaming and handle sudden traffic spikes during live events.",
    "Design a caching layer strategy for an e-commerce platform with high read "
    "traffic and frequent inventory updates, addressing cache invalidation.",
    "Design an event-driven microservices architecture for an order fulfillment "
    "system, specifying how services handle eventual consistency and retries.",
    "Design a disaster recovery architecture for a financial services platform "
    "with a recovery time objective of under 5 minutes across two regions.",
    "Design a search infrastructure architecture that supports fuzzy matching, "
    "faceted filtering, and sub-second latency over 500 million documents.",
    "Design an authentication and authorization architecture for a platform with "
    "third-party plugin developers who need scoped API access.",
    "Design a logging and observability architecture for a system composed of "
    "200+ microservices, including trace correlation across service boundaries.",
]

_TIER3_DEBUG = [
    "Debug this multi-threaded Java service that leaks memory under high load: the "
    "thread pool grows unbounded because tasks are submitted faster than they "
    "complete and the queue has no backpressure mechanism.",
    "Debug this Go program exhibiting a goroutine leak: goroutines are blocked "
    "forever waiting on a channel that is never closed after the parent context "
    "is cancelled.",
    "Debug this C++ service crashing intermittently under concurrent access: a "
    "shared std::vector is being mutated from multiple threads without a mutex, "
    "causing data races and heap corruption.",
    "Debug this Python asyncio application deadlocking under load: two coroutines "
    "are acquiring the same pair of locks in opposite order, causing a circular "
    "wait.",
    "Debug this Node.js server experiencing a memory leak: event listeners are "
    "being attached on every request but never removed, causing the listener "
    "list to grow unbounded.",
    "Debug this Rust program with a subtle race condition around an Arc<Mutex<T>> "
    "where a read-modify-write sequence is not atomic across two separate lock "
    "acquisitions.",
    "Debug this database connection pool exhaustion issue under concurrent "
    "requests: connections are checked out but never returned when an exception "
    "is thrown mid-transaction.",
    "Debug this distributed system experiencing split-brain behavior during "
    "network partitions, where two nodes both believe they are the leader.",
    "Debug this producer-consumer queue implementation that occasionally drops "
    "messages under high throughput, tracing the race condition in the buffer "
    "index update.",
    "Debug this Kubernetes deployment that intermittently OOM-kills pods under "
    "load, correlating the memory growth pattern with a suspected unbounded "
    "in-memory cache.",
    "Debug this multi-threaded C service with a use-after-free bug that only "
    "manifests under specific thread interleavings during shutdown.",
    "Debug this microservice exhibiting cascading failures under partial outages, "
    "where a lack of circuit breaking causes retry storms that overwhelm a "
    "downstream dependency.",
]

_TIER3_LEGAL = [
    "Analyze this contract clause for ambiguity and potential loopholes: 'The "
    "Vendor shall deliver the goods in a timely manner, subject to reasonable "
    "delays.' Identify how 'timely' and 'reasonable' could be exploited.",
    "Analyze this non-compete clause for enforceability issues across "
    "jurisdictions with differing standards, and identify potential ambiguities "
    "in scope and duration.",
    "Analyze this indemnification clause for gaps in coverage and explain how "
    "the ambiguous allocation of liability could be interpreted differently by "
    "each party.",
    "Analyze this termination clause for conflicting notice-period language "
    "between two sections of the agreement and explain the resulting legal risk.",
    "Analyze this force majeure clause and identify which triggering events are "
    "ambiguously defined, creating potential disputes during a supply disruption.",
    "Analyze this data processing agreement clause for compliance gaps against "
    "cross-border data transfer requirements and flag ambiguous liability terms.",
    "Analyze this intellectual property assignment clause for ambiguity around "
    "ownership of work created using third-party open-source components.",
    "Analyze this limitation-of-liability clause for internal inconsistency "
    "between the cap amount stated in two different sections of the contract.",
    "Analyze this arbitration clause for ambiguity regarding which jurisdiction's "
    "procedural rules govern in the event of a cross-border dispute.",
    "Analyze this warranty clause for conflicting language that could be read as "
    "either limiting or expanding the vendor's liability for defects.",
    "Analyze this confidentiality clause for loopholes that could allow a party "
    "to disclose information under an overly broad 'legally required' exception.",
    "Analyze this change-of-control clause for ambiguity in whether an internal "
    "corporate restructuring would trigger the consent requirement.",
]

_TIER3_LOGIC_PUZZLE = [
    "Solve this logic puzzle: five friends each own a different pet and live in "
    "differently colored houses in a row; given these ten clues about "
    "adjacency, ownership, and color, determine who owns the fish.",
    "Solve this constraint satisfaction puzzle: schedule seven meetings across "
    "three rooms and four time slots such that no attendee has overlapping "
    "meetings and each room's capacity constraint is respected.",
    "Solve this multi-constraint puzzle: allocate six tasks to four workers such "
    "that total workload is balanced, no worker exceeds their skill-matched "
    "task limit, and two specific tasks cannot be assigned to the same worker.",
    "Solve this logic grid puzzle involving eight suspects, each with an alibi, "
    "a motive, and a weapon, where only one combination satisfies all twelve "
    "given constraints.",
    "Solve this optimization puzzle: pack a set of differently sized boxes into "
    "a truck with a fixed volume and weight limit to maximize total value "
    "while respecting a stacking-order constraint.",
    "Solve this river-crossing style puzzle with four items and two people "
    "where certain items cannot be left alone together, and determine the "
    "minimum number of crossings required.",
    "Solve this scheduling puzzle with cyclical dependency constraints between "
    "eight tasks, determining a valid ordering that also minimizes total "
    "project completion time.",
    "Solve this seating arrangement puzzle for ten guests around a table with "
    "constraints on who must sit next to or across from whom, and determine if "
    "a valid arrangement exists.",
    "Solve this multi-step logic puzzle involving three tribes who always lie, "
    "always tell the truth, or alternate, determining each speaker's tribe "
    "from their statements.",
    "Solve this resource allocation puzzle: distribute a fixed budget across "
    "five projects with diminishing returns curves to maximize total expected "
    "value subject to a minimum funding constraint per project.",
    "Solve this combinatorial puzzle: determine how many distinct ways a "
    "committee of five can be selected from twelve candidates given that two "
    "specific candidates refuse to serve together.",
    "Solve this multi-constraint routing puzzle: find the delivery route "
    "visiting nine locations that minimizes total distance while respecting "
    "time-window constraints at each stop and a single vehicle capacity limit.",
]

TIER3 = (
    _TIER3_MATH_PROOF
    + _TIER3_SYSTEM_DESIGN
    + _TIER3_DEBUG
    + _TIER3_LEGAL
    + _TIER3_LOGIC_PUZZLE
)

DATASET: list[tuple[str, int]] = (
    [(p, 1) for p in TIER1] + [(p, 2) for p in TIER2] + [(p, 3) for p in TIER3]
)
