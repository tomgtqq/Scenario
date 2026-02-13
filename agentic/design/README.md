# 📋 CultPass Autonomous Knowledge Agent - Multi-Agent System

## 🎯 Introduction

This README contains the design of the **Multi-Agent System (MAS)** for the Autonomous Knowledge Agent, built for CultPass - a cultural experience subscription service. The system autonomously processes support tickets, makes routing decisions, retrieves relevant information, and resolves or escalates issues intelligently.

## 📋 Requirements

### Project Specification

This project is derived from the **UDA-Hub (Universal Decision Agent)** concept, designed to plug into existing customer support systems and intelligently resolve tickets. This is not just another FAQ bot - it's an agentic system that **reads, reasons, routes, and resolves**, acting as the operational brain behind support teams.

## 📊 High-Level Description

### Key Capabilities

| Capability | Description |
|---|---|
| **Multi-Agent Architecture** | LangGraph-powered orchestration of specialized agents (Orchestrator, Classifier, Fetchers, Resolver, Escalation, Memory) |
| **Input Handling** | Process natural language support tickets with rich metadata (platform, urgency, user history, account context) |
| **Decision Routing** | Dynamic workflow adaptation based on classification confidence scores and content analysis |
| **Knowledge Retrieval** | Multi-source information gathering: FAQ articles, historical tickets, user reservations |
| **Resolution Generation** | Context-aware response composition with self-assessed quality scoring |
| **Intelligent Escalation** | Confidence-based handoff to human support with detailed escalation reasoning |
| **Memory Integration** | Short-term session state management and long-term user preference persistence |

### Inputs & Deliverables

**Inputs:**
- Incoming support ticket (natural language text + metadata)
- Internal knowledge base (FAQ articles from `cultpass_articles.jsonl`)
- User reservation data (from cultpass database)
- Historical ticket data (from udahub database)
- Long-term memory store (user preferences, cached via shelve)

**Deliverables:**

A LangGraph-powered multi-agent system that:
- Understands ticket intent and context
- Routes dynamically to appropriate agents with tool access
- Retrieves and synthesizes information from multiple sources
- Resolves tickets with confidence scoring or escalates with justification
- Maintains and updates long-term user memory

### Key Takeaway

**Primary Goal:** The Autonomous Knowledge Agent accepts tickets raised by CultPass users, understands them, makes decisions about required information (FAQ articles, previously resolved tickets, user reservations), and either provides a comprehensive resolution OR escalates to human support when confidence is low.

## ⚙️ Functional Requirements

| ID | Requirement |
|---|---|
| **FR-01** | System accepts questions in ticket format with metadata (date, user, priority, channel) |
| **FR-02** | System classifies tickets into relevant categories using dynamic tag sets |
| **FR-03** | System retrieves user's past tickets when historically relevant |
| **FR-04** | System retrieves user's active reservations when event/booking related |
| **FR-05** | System fetches relevant FAQ articles based on ticket classification |
| **FR-06** | System composes context-aware responses utilizing all retrieved information |
| **FR-07** | System self-assesses resolution quality with confidence scoring |
| **FR-08** | System escalates low-confidence tickets with detailed reasoning |
| **FR-09** | System extracts and persists user preferences for personalization |
| **FR-10** | System maintains conversation state throughout ticket session |

## 🔒 Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| **NFR-01** | Modularity | Loosely coupled agents with single responsibilities |
| **NFR-02** | Extensibility | New agent types can be added without workflow disruption |
| **NFR-03** | Configurability | Thresholds configurable per account/deployment |
| **NFR-04** | Observability | Graph visualization and state inspection capabilities |
| **NFR-05** | Resilience | Graceful degradation with fallback tags and defaults |
| **NFR-06** | Performance | Recursion limits and optimized database queries |
| **NFR-07** | Maintainability | Clear separation of concerns and PEP 8 compliance |
## 🏗️ Design

### Architecture Pattern: Orchestrator-based Multi-Agent System

Initially, a Network-type architecture was considered, but even at the paper-design stage it proved too complex. The final design settles on an **Orchestrator architecture** where a central controller agent directs workflow through specialized nodes based on state conditions and confidence thresholds.

```
                    ┌─────────────────┐
                    │   ORCHESTRATOR  │
                    │   (Controller)  │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
    ┌─────────┐       ┌─────────────┐     ┌────────────┐
    │CLASSIFIER│       │TICKET_FETCHER│     │   RESOLVER │
    └────┬────┘       └──────┬──────┘     └─────┬──────┘
         │                   │                  │
         ▼                   ▼                  ▼
    ┌─────────────┐   ┌─────────────┐     ┌────────────┐
    │RESERVATION  │   │  ARTICLE    │     │ ESCALATION │
    │  FETCHER    │   │  FETCHER    │     │   AGENT    │
    └─────────────┘   └─────────────┘     └─────────────┘
                                                    │
                                                    ▼
                                           ┌─────────────────┐
                                           │ MEMORY_UPDATER │
                                           └─────────────────┘
```

### AgentState Definition

The `AgentState` is the central data structure passed between agents, containing all ticket information, retrieved data, and decision scores:

```python
class AgentState(MessagesState):
    # Core ticket information
    ticket_text: str
    ticket_metadata: Dict[str, str]
    account_id: str
    user_id: str
    user_preference: Optional[str] = None

    # Classification results
    tags: List[str] = []
    classification_score: float = -1.0
    needs_ticket_history_score: float = -1.0
    needs_reservations_score: float = -1.0

    # Fetched data
    previous_tickets: List[Dict[str, str]] = []
    reservations: List[Dict[str, str]] = []
    relevant_articles: List[Dict[str, str]] = []

    # Resolution results
    resolution_text: Optional[str] = None
    resolution_score: float = -1.0

    # Escalation results
    escalation_reason: Optional[str] = None
    urgency_level: Optional[str] = None

    # Memory updates
    should_update_preference: bool = False
    new_preference: Optional[str] = None
```
## 👥 Roles & Responsibilities

### Agent 1: Orchestrator
**File:** `orchestrator.py`

| Responsibility | Description |
|---|---|
| **Workflow Control** | Determines which graph nodes must be visited unconditionally vs conditionally |
| **Threshold Management** | Evaluates confidence scores against configurable thresholds |
| **Cache Management** | Loads user preferences from persistent storage at workflow start |
| **Memory Persistence** | Saves updated user preferences at workflow completion |
| **State Reset** | Resets internal state flags for new ticket processing |

**Decision Logic:**
1. Routes to **CLASSIFIER** first (always)
2. Determines need for **TICKET_FETCHER/RESERVATION_FETCHER** based on classification scores
3. Routes to **RESOLUTION_AGENT** after all data is gathered
4. Evaluates resolution score; routes to **ESCALATION_AGENT** if below threshold
5. Routes to **MEMORY_UPDATER** for successful resolutions
6. Terminates workflow appropriately

### Agent 2: Ticket Classifier
**File:** `classifier.py`

| Responsibility | Description |
|---|---|
| **Tag Assignment** | Dynamically generates classification schema from account-specific FAQ tags |
| **Intent Analysis** | Assigns 1+ relevant tags to the ticket from available tag set |
| **Confidence Scoring** | Self-assesses classification clarity (0-100) |
| **Historical Need Assessment** | Scores likelihood that historical tickets are needed (0-100) |
| **Reservation Need Assessment** | Scores likelihood that reservation data is needed (0-100) |

**Key Feature:** Uses `@cache` decorator to memoize dynamically generated Pydantic schemas per account, preventing repeated database queries for tag lists.

### Agent 3: Ticket Fetcher
**File:** `fetchers/ticket_fetcher.py`

| Responsibility | Description |
|---|---|
| **Historical Retrieval** | Fetches all previous support tickets for the specific user |
| **Context Building** | Structures ticket data with content, tags, and metadata |
| **Relevance Ordering** | Returns tickets in chronological order (newest first) |

**Base Class:** Inherits from `BaseFetcherAgent` which provides common React agent setup and structured response handling.

### Agent 4: Reservation Fetcher
**File:** `fetchers/reservation_fetcher.py`

| Responsibility | Description |
|---|---|
| **Reservation Retrieval** | Fetches all current/upcoming reservations for the user |
| **Experience Joining** | Joins reservation data with experience details via SQL relationships |
| **Status Tracking** | Returns reservation status, dates, and event information |

### Agent 5: Article Fetcher
**File:** `fetchers/articles_fetcher.py`

| Responsibility | Description |
|---|---|
| **Knowledge Retrieval** | Fetches FAQ articles matching ticket classification tags |
| **Fallback Selection** | If no tags match, selects single best article via semantic relevance |
| **Result Structuring** | Returns articles with title, content, and tag metadata |

**Special Logic:** When tags are empty or no matches found, the agent intelligently selects the single most relevant article from the entire knowledge base.

### Agent 6: Resolution Agent
**File:** `resolver.py`

| Responsibility | Description |
|---|---|
| **Information Synthesis** | Combines ticket details, user history, reservations, and articles |
| **Response Composition** | Crafts comprehensive, empathetic, and actionable resolutions |
| **Quality Self-Assessment** | Scores resolution quality (0-100) based on relevance and completeness |
| **Context Personalization** | Adapts tone and detail level based on stored user preferences |

**Resolution Framework:**
- 🔹 **ACKNOWLEDGE** - Restate problem to demonstrate understanding
- 🔹 **EXPLAIN** - Provide clear step-by-step instructions
- 🔹 **CONTEXT** - Reference relevant information from all sources
- 🔹 **PERSONALIZE** - Adapt to user's communication preferences
- 🔹 **VERIFY** - Include confirmation steps or next expectations

### Agent 7: Escalation Agent
**File:** `escalator.py`

| Responsibility | Description |
|---|---|
| **Escalation Decision** | Triggered when resolution confidence falls below threshold |
| **Justification Generation** | Produces clear reasoning for why automatic resolution failed |
| **Urgency Classification** | Assigns priority level: low, medium, high, or critical |
| **Context Packaging** | Prepares comprehensive escalation report for human agents |

**Urgency Levels:**
- 🔴 **critical** - Service outage, security breach, financial impact, multiple affected users
- 🟠 **high** - Single user blocked from core functionality, imminent event issues
- 🟡 **medium** - Feature requests, complex questions, policy clarifications
- 🟢 **low** - General inquiries, feedback, non-urgent account changes

### Agent 8: Memory Updater
**File:** `memory_updater.py`

| Responsibility | Description |
|---|---|
| **Preference Extraction** | Identifies user communication style, technical level, and specific requests |
| **Pattern Recognition** | Detects recurring issues and successful resolution patterns |
| **Summarization** | Creates one-sentence resolution summaries for future reference |
| **Update Decision** | Determines if new information warrants persistent storage |

**Memory Categories:**
- 💬 Communication preferences (concise, detailed, casual, formal)
- 🧠 Technical expertise level (beginner, intermediate, advanced)
- ⚙️ Specific handling requests (email only, avoid calls, language preferences)
- ✅ Successful resolution patterns and workarounds
## 🔄 Communication & Data Flow

### Workflow Sequence

```
┌──────────┐
│  START   │
└────┬─────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│           ORCHESTRATOR (Entry Point)            │
│   1. Load user preferences from cache           │
│   2. Route to CLASSIFIER                       │
└─────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│              CLASSIFIER AGENT                   │
│   1. Assign relevant tags                       │
│   2. Score: classification confidence           │
│   3. Score: needs ticket history?               │
│   4. Score: needs reservations?                 │
└─────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│           ORCHESTRATOR (Decision)               │
│   IF needs_ticket_history_score ≥ threshold:    │
│       Route to TICKET_FETCHER                  │
│   ELIF needs_reservations_score ≥ threshold:    │
│       Route to RESERVATION_FETCHER             │
│   ELSE:                                         │
│       Route to ARTICLE_FETCHER                 │
└─────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│         DATA FETCHING AGENTS                    │
│   • TICKET_FETCHER - Historical tickets        │
│   • RESERVATION_FETCHER - User bookings        │
│   • ARTICLE_FETCHER - FAQ knowledge           │
└─────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│           ORCHESTRATOR (Continue)               │
│   Route to RESOLUTION_AGENT                    │
└─────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│              RESOLUTION AGENT                   │
│   1. Synthesize all available information       │
│   2. Generate comprehensive resolution          │
│   3. Self-assess quality score (0-100)         │
└─────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────┐
│           ORCHESTRATOR (Evaluation)             │
│   IF resolution_score ≥ threshold:              │
│       Route to MEMORY_UPDATER                  │
│   ELSE:                                         │
│       Route to ESCALATION_AGENT                │
└─────────────────────────────────────────────────┘
     │
     ├──────────────────┬──────────────────┐
     ▼                  ▼                  ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│  ESCALATION │  │    MEMORY   │  │     END     │
│    AGENT    │  │   UPDATER   │  │             │
└──────┬──────┘  └──────┬──────┘  └─────────────┘
       │                │
       ▼                ▼
┌─────────────┐  ┌─────────────┐
│  ESCALATION │  │  PERSIST    │
│   REASON    │  │ PREFERENCES │
└─────────────┘  └─────────────┘
       │                │
       └────────────────┴─────────► END
```

### Data Flow Patterns

| Pattern | Description | Example |
|---|---|---|
| **Sequential** | Linear execution path | Classifier → Fetchers → Resolution |
| **Conditional** | Branching based on scores | Needs reservations? → ReservationFetcher |
| **Parallel Capable** | Independent data fetching | Ticket + Reservation fetching can be parallelized |
| **Feedback Loop** | Evaluation → Decision | Resolution score → Escalate or Continue |
| **Termination** | End state reached | Memory update complete |

### State Mutation Flow

```
INITIAL STATE
    │
    ▼
┌────────────────────────────────────────────────────┐
│ {ticket_text, metadata, account_id, user_id}       │
└────────────────────────────────────────────────────┘
    │
    ▼ (Classifier)
┌────────────────────────────────────────────────────┐
│ +tags, +classification_score,                      │
│ +needs_ticket_history_score, +needs_reservations_ │
│  score                                             │
└────────────────────────────────────────────────────┘
    │
    ▼ (Fetchers)
┌────────────────────────────────────────────────────┐
│ +previous_tickets, +reservations,                 │
│ +relevant_articles                                │
└────────────────────────────────────────────────────┘
    │
    ▼ (Resolver)
┌────────────────────────────────────────────────────┐
│ +resolution_text, +resolution_score               │
└────────────────────────────────────────────────────┘
    │
    ▼ (Escalator/Memory)
┌────────────────────────────────────────────────────┐
│ +escalation_reason, +urgency_level OR             │
│ +should_update_preference, +new_preference        │
└────────────────────────────────────────────────────┘
```
## 🧩 Component Relationships

### Directory Structure (Implemented)

```
agentic/
├── agents/
│   ├── __init__.py              # Public interface exports
│   ├── constants.py             # Agent names, thresholds, defaults
│   ├── base.py                  # BaseAgent, CommandBuilder, mixins
│   ├── states.py                # AgentState + all Pydantic schemas
│   ├── orchestrator.py          # Workflow controller
│   ├── classifier.py            # Ticket classifier
│   ├── fetchers/                # Data retrieval agents
│   │   ├── __init__.py
│   │   ├── base_fetcher.py      # BaseFetcherAgent class
│   │   ├── ticket_fetcher.py    # Historical ticket retrieval
│   │   ├── reservation_fetcher.py # User booking retrieval
│   │   └── articles_fetcher.py  # FAQ knowledge retrieval
│   ├── resolver.py              # Resolution generator
│   ├── escalator.py             # Escalation handler
│   └── memory_updater.py        # Long-term memory manager
├── tools/
│   └── tools.py                 # LangChain tool functions (DB queries)
└── agentic_app.py               # Main application entry point
```

### Database Schema Integration

| Database | Purpose | Models |
|---|---|---|
| **UDAHUB** (core/udahub.db) | Support system data | Account, Knowledge, Ticket, TicketMetadata, TicketMessage, User |
| **CULTPASS** (external/cultpass.db) | Business domain data | User, Experience, Reservation, Subscription |

## 🚀 Configuration & Extensibility

### Threshold Configuration

All decision thresholds are centrally managed in `constants.py` and can be overridden per deployment:

```python
DEFAULT_CLASSIFICATION_THRESHOLD = 70.0
DEFAULT_TICKET_HISTORY_THRESHOLD = 70.0
DEFAULT_RESERVATIONS_THRESHOLD = 70.0
DEFAULT_RESOLUTION_THRESHOLD = 70.0
```

### Adding New Agents

1. Create new agent file (or in appropriate subdirectory)
2. Implement `BaseAgent` interface with `__call__(state) -> Command`
3. Add agent name constant to `constants.py`
4. Import and instantiate in `agentic_app.py`
5. Add routing logic to `OrchestratorAgent._determine_next_agent()`

### Adding New Tools

1. Implement SQLAlchemy query function in `tools/tools.py`
2. Decorate with `@tool` for LangChain compatibility
3. Import tool in corresponding fetcher agent
4. Add tool to agent's tools list in `create_react_agent()`

## 📈 Performance Considerations

| Aspect | Implementation |
|---|---|
| **Database Connections** | Connection pooling via SQLAlchemy engine |
| **Query Optimization** | joinedload and selectinload for eager loading |
| **Caching** | `@functools.cache` for dynamic schemas, shelve for user preferences |
| **Recursion Control** | Configurable recursion_limit in graph invocation |
| **Memory Management** | Session-level state only, no cross-ticket leakage |
| **LLM Token Efficiency** | Truncated tag lists, concise prompting |

## 🔬 Observability & Debugging

| Feature | Implementation |
|---|---|
| **Graph Visualization** | Mermaid PNG export via `draw_mermaid_png()` |
| **State Inspection** | Full state dictionary available in responses |
| **Orchestrator Tracing** | Internal state flags (_classification_processed, etc.) |
| **Database Verification** | `verify_database_connections()` utility |
| **Logging** | Module-level loggers with debug/warning/error levels |

## ✅ Conclusion

The CultPass Autonomous Knowledge Agent successfully implements a production-ready multi-agent system that:

- ✨ Understands natural language support tickets through intelligent classification
- 🔍 Retrieves relevant information from multiple heterogeneous data sources
- 🎯 Decides dynamically based on confidence scores and content analysis
- 💬 Resolves tickets with comprehensive, personalized responses
- 🚀 Escalates appropriately when confidence is low, with detailed reasoning
- 🧠 Learns by extracting and persisting user preferences over time

The system demonstrates **true agency** — it doesn't just automate responses, it decides how to automate based on context, confidence, and configurable business logic.

---

| Attribute | Value |
|---|---|
| **Version** | 1.0.0 |
| **Last Updated** | February 13, 2026 |
| **Architecture** | LangGraph Orchestrator-based Multi-Agent System |
| **Status** | ✅ Production Ready |