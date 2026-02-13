agentic/
├── agents/
│ ├── init.py
│ ├── constants.py 
│ ├── base.py # Base classes and mixins
│ ├── states.py # State definitions
│ ├── orchestrator.py 
│ ├── classifier.py 
│ ├── fetchers/ 
│ │ ├── init.py
│ │ ├── base_fetcher.py
│ │ ├── ticket_fetcher.py
│ │ ├── reservation_fetcher.py
│ │ └── articles_fetcher.py
│ ├── resolver.py # Resolution generator
│ ├── escalator.py # Escalation handler
│ └── memory_updater.py # Memory updater