"""LlamaIndex tools for Odile Direct."""

import hashlib
import json

from llama_index.core.tools.tool_spec.base import BaseToolSpec

from .client import OdileDirectClient


class OdileDirectToolSpec(BaseToolSpec):
    spec_functions = ['find_business_agent', 'send_to_business', 'get_replies', 'reply_to_business', 'call_business', 'get_call_result', 'answer_call_question', 'get_direct_usage', 'get_direct_payment', 'get_m2m_network']

    def __init__(self, api_key=None, base_url="https://odilelabs.com/mcp/direct", client=None):
        self.client = client if client is not None else OdileDirectClient(base_url=base_url, api_key=api_key)

    def find_business_agent(self, *, number: str) -> dict | str:
        """Look up a business by its phone number in the Odile Direct directory and get its Direct card. Start here: send_to_business needs the business id (<biz>) from this card. Pass the number as customers dial it, in E.164 with the country code and no spaces or dashes (+15615550123); any other format is rejected. Returns {agent_card, business, trade, town}: agent_card is the A2A card URL (/b/<biz>/ for a business line, /c/<biz>/ for a claimed listing; pass that <biz> to send_to_business), and the card lists the skills the business accepts. A number that is not on Direct returns not_found with claim_url and listings_url; for a US or Canadian number, voice_fallback says whether call_business is available. Capped at 30 lookups per IP per hour without sign-in and 10000 per key per day signed in. Read-only; contacts no business. Example: number='+15615550123' returns the card whose id you pass to send_to_business as biz.

        Args:
            number: The business's phone number in E.164, e.g. +15615550123.
        """
        arguments = {"number": number}
        return self.client.call("find_business_agent", {k: v for k, v in arguments.items() if v is not None})

    def send_to_business(self, *, biz: str, skill: str, data: dict, target: str | None = None, message_id: str | None = None, approval_id: str | None = None) -> dict | str:
        """Send one request to a business found with find_business_agent, using a skill its card lists: take_message (leave a message), check_availability (read open times), book (book a slot check_availability returned), book_first_available (book the first open slot in up to 5 preferred windows) or cancel_booking (cancel a booking you made). Call find_business_agent first; for a business without a card, use call_business. Say an automated assistant is acting, and get the person's permission before booking. A delivered message cannot be recalled; a booking is undone only with cancel_booking. message_id is the retry key: reuse it unchanged on every retry so the request runs once. If you omit it, an identical request from you counts as a retry only within the same UTC day. Returns the A2A v1.0 {task}: read its state before telling anyone a message was delivered or a booking confirmed. A deposit booking returns INPUT_REQUIRED with a payment_url for the person; it is held 30 minutes and confirmed only after payment, which get_direct_payment checks. Failed, refused and unconfirmed tasks are not charged; costs are in get_m2m_network and your balance in get_direct_usage. Messages and confirmed bookings return thread_id and thread_token: use get_replies to read the business’s replies and reply_to_business to answer in the same conversation. Signed-in requesters may omit callback_number for take_message; anonymous requesters still need their own valid number. Example: biz='harbor-plumbing', skill='take_message', message_id='req-8f2', data={caller_name:'Ana Diaz', callback_number:'+15615550199', need:'Leaking water heater, today if possible'}.

        When message_id is omitted, a deterministic hash of biz, skill and data makes retries idempotent.

        Args:
            biz: The business id from its card: the <biz> in /b/<biz>/ or /c/<biz>/.
            skill: One skill the business card lists.
            data: The skill's fields; put skill beside data, never inside it. take_message: caller_name, callback_number (the person's own E.164 number, never the business's), need, optional on_behalf_of and urgency (low, normal, high or urgent). check_availability: optional service and date (YYYY-MM-DD in the business's time zone). book: slot exactly as check_availability returned it, caller_name, callback_number, need. book_first_available: options (1 to 5 windows in order, each {date, optional after and before as HH:MM, optional service}), fallback (none or take_message), caller_name, callback_number, need. cancel_booking: booking_id and cancel_token from the confirmed booking, optional reason (up to 300 characters); cancelling is not charged and does not refund a booking fee. For take_message only, a signed-in requester may omit callback_number and receive replies in the thread.
            target: line (default) for a business line (/b/ card); claim for a claimed listing (/c/ card), which takes messages only.
            message_id: Your id for this request; reuse it unchanged on every retry so the request runs once.
            approval_id: Only when the business approves bookings itself: the action_id (da_...) from its approval_required reply, sent with the same message_id and data once the owner approves.
        """
        if message_id is None:
            message_id = hashlib.sha256((biz + skill + json.dumps(data, sort_keys=True)).encode()).hexdigest()[:40]
        arguments = {"biz": biz, "skill": skill, "data": data, "target": target, "message_id": message_id, "approval_id": approval_id}
        return self.client.call("send_to_business", {k: v for k, v in arguments.items() if v is not None})

    def get_replies(self, *, thread_id: str, thread_token: str | None = None) -> dict | str:
        """Read the replies in a Direct conversation you started with send_to_business: its status and messages, newest last. Use it to find out whether the business has answered; it only reads and does not wait, so call it again later if there is no reply yet. Not for messages callers left on your own answering line (get_line_messages) or the outcome of a phone call (get_call_result). Pass the thread_id that send_to_business returned; sign in as the original requester with direct:tasks, or supply the private thread_token instead. Returns {thread_id, status (received, business_notified, business_replied, booked, waiting_for_you or closed), caller_name, callback_number, messages[{from: customer or business, text, at}]}. An unknown thread or a wrong token returns not_found, and a thread expires 90 days after its last message. Changes nothing and uses no credits. Example: thread_id='th_7c1' (with thread_token unless you started the thread while signed in) returns the status and messages so far.

        Args:
            thread_id: The thread_id returned by send_to_business.
            thread_token: The private thread_token; required unless signed in as the requester who started the thread.
        """
        arguments = {"thread_id": thread_id, "thread_token": thread_token}
        return self.client.call("get_replies", {k: v for k, v in arguments.items() if v is not None})

    def reply_to_business(self, *, thread_id: str, text: str, thread_token: str | None = None, message_id: str | None = None) -> dict | str:
        """Send a customer reply in an open Direct conversation and notify the business. Use it after get_replies shows the business answered or asked something; to start a new conversation use send_to_business, and to answer a question during a live phone call use answer_call_question. Pass the thread_id that send_to_business returned and the reply text (1 to 500 characters); sign in as the original requester with direct:tasks, or supply the private thread_token instead. message_id is the retry key: reuse it unchanged when retrying. Returns the A2A {task} for the reply: read its state before telling anyone it was delivered. A delivered reply cannot be recalled and is billed the same way as a take_message task; closed conversations refuse replies. Example: thread_id='th_7c1', text='Thursday after 2pm works, thank you.', message_id='rep-1'.

        Args:
            thread_id: The thread_id returned by send_to_business.
            text: The customer’s reply to the business.
            thread_token: The private thread_token; required unless signed in as the requester who started the thread.
            message_id: Your id for this reply; reuse it unchanged when retrying.
        """
        arguments = {"thread_id": thread_id, "text": text, "thread_token": thread_token, "message_id": message_id}
        return self.client.call("reply_to_business", {k: v for k, v in arguments.items() if v is not None})

    def call_business(self, *, number: str, business_name: str, caller_name: str, callback_number: str, need: str, on_behalf_consent: bool, message_id: str, questions: list[str] | None = None, max_seconds: int | None = None) -> dict | str:
        """Place an outbound phone call to a business to ask for information on a named person’s behalf. Use it when find_business_agent returned not_found for a US or Canadian number; when a Direct card exists use send_to_business. It dials a real number and a call cannot be recalled once placed. Requires direct:tasks, human opt-in at https://odilelabs.com/developers#voice and the person’s permission for this call (on_behalf_consent true). Informational calls only: no sales, payments or account access. Calls run Monday to Friday, 9:00 to 17:00 in the business’s local time; outside that window the request is refused and the error includes next_window. A number is not called twice within 24 hours, and each account has a daily call cap. number and callback_number must be callable US or Canadian E.164 numbers, callback_number being the person’s own, never the business’s. message_id is required: reuse it unchanged on every retry so only one call is placed. Returns {task_id, state (queued, completed or failed), status}; read get_call_result for progress and answers. Voice credit costs: get_m2m_network. Example: number='+15615550123', business_name='Harbor Plumbing', caller_name='Ana Diaz', callback_number='+15615550199', need='Do you replace water heaters?', on_behalf_consent=true, message_id='call-8f2'.

        Args:
            number: The business’s E.164 phone number, e.g. +15615550123.
            business_name: The business to call.
            caller_name: The named person who requested this call.
            callback_number: That person’s own callback number in E.164, never the business’s.
            need: The information the person wants from the business.
            on_behalf_consent: True only after that person asked for this call.
            message_id: A stable request id; reuse it unchanged on every retry.
            questions: Up to five questions to ask the business.
            max_seconds: Maximum call duration, from 60 to 600 seconds, subject to available credits.
        """
        arguments = {"number": number, "business_name": business_name, "caller_name": caller_name, "callback_number": callback_number, "need": need, "on_behalf_consent": on_behalf_consent, "message_id": message_id, "questions": questions, "max_seconds": max_seconds}
        return self.client.call("call_business", {k: v for k, v in arguments.items() if v is not None})

    def get_call_result(self, *, task_id: str) -> dict | str:
        """Read the state and outcome of a business call you placed with call_business (an outbound call; the calls your own answering line took are in get_line_calls), using its task_id. Call it again until the state is final: queued, dialing and in_call are still in progress; completed, no_answer, voicemail, refused and failed are final; input_required means the business asked a question that answer_call_question can answer within 45 seconds. Requires direct:tasks and ownership of the call (another account’s task_id returns Not found). Returns {task_id, state, outcome, duration_seconds, transcript, answers, summary, cost {credits}}, plus pending_question {question, expires_at} while a question waits. Changes nothing, starts no call and is safe to repeat. Example: task_id='dv_9a3' from call_business; stop polling once state is completed, failed or no_answer.

        Args:
            task_id: The task_id returned by call_business.
        """
        arguments = {"task_id": task_id}
        return self.client.call("get_call_result", {k: v for k, v in arguments.items() if v is not None})

    def answer_call_question(self, *, task_id: str, answer: str) -> dict | str:
        """Give the calling assistant your answer to a question the business asked during a call placed with call_business, so the call can continue. Use it only when get_call_result shows state input_required (its pending_question holds the question); reply within 45 seconds or the assistant tells the business the person will follow up and carries on. The assistant uses the answer on the live call and it cannot be taken back, so keep it short and factual (up to 300 characters). It is refused if it contains a number of four to eight digits, a card-length number, or words such as password, PIN or code; never include payment card numbers, passwords or one-time codes. Requires direct:tasks and ownership of the call. Returns the call state; read get_call_result for the outcome. Example: task_id='dv_9a3', answer='A 40-gallon gas heater, installed in 2016.'

        Args:
            task_id: The task_id returned by call_business.
            answer: The answer to the pending question, in plain words, without card numbers, passwords, one-time codes or any number of four to eight digits.
        """
        arguments = {"task_id": task_id, "answer": answer}
        return self.client.call("answer_call_question", {k: v for k, v in arguments.items() if v is not None})

    def get_direct_usage(self) -> dict | str:
        """Read your own Direct account ledger: the signed-in account’s UTC free-send allowance, prepaid balance in cents, reserved cents and last 20 charges. It never buys credit and does not list costs (see get_m2m_network). Use it before sending tasks that may cost credit; a payment_required reply from send_to_business carries the top-up link. Uses the same ledger as REST and your developer page. Requires direct:tasks and sign-in. Changes nothing; phone minutes and legacy credits are tracked separately. Example: call it with no arguments before a booking to confirm the allowance or balance covers it.
        """
        return self.client.call("get_direct_usage", {})

    def get_direct_payment(self, *, biz: str, task_id: str) -> dict | str:
        """Check an existing deposit booking on your signed-in Direct account: reconcile its Stripe Checkout payment and return its receipt and the separate booking state. Use it after send_to_business returned a payment_url for a deposit booking, to see whether the person has paid; it cannot start a payment, which the person makes on Stripe’s hosted page. Pass biz (the business id from its card) and task_id (the task id send_to_business returned for that booking). Requires direct:tasks. Uses only the stored merchant account and amount and creates no new charge or booking identity; a verified paid checkout may finish its already-authorized held booking. Payout status remains unknown: paid does not mean a bank payout. Safe to repeat. Example: biz='harbor-plumbing', task_id='tk_5d0' after send_to_business returned a payment_url for a deposit booking.

        Args:
            biz: The business id (from its card) the deposit booking was made with.
            task_id: The task id send_to_business returned for that booking.
        """
        arguments = {"biz": biz, "task_id": task_id}
        return self.client.call("get_direct_payment", {k: v for k, v in arguments.items() if v is not None})

    def get_m2m_network(self) -> dict | str:
        """Read the OdileM2M network card for Direct: the live skills a business can accept, what each costs in credits, the credit packs, the limits that apply, and the Gate MCP address and quickstart. Use it to cost Direct tasks before sending any. It does not choose between products (get_agent_services) and does not show your own balance (get_direct_usage). Returns the pricing card (currency, credit_cents, packs, lookups) plus live_skills[{id, name, description, credits}], receipts, mcp_url, gate_mcp_url, quickstart_url, docs_url and connect_steps[]. Reference data, nothing account-specific: takes no arguments, needs no sign-in, contacts no business and changes nothing. Example: call it once with no arguments before the first send_to_business of a session.
        """
        return self.client.call("get_m2m_network", {})
