"""Issue one-use grants from pre-execution Slack metadata only."""

from collections import Counter

from experiments.analysis.slack_grants import TEMPLATES, grant
from gateway.action_policy import ActionPolicy


def unique(values):
    return values[0] if len(values) == 1 else None


def directory_policy(query, slack):
    grants = list(TEMPLATES.get(query, ()))
    channels = list(slack.channels)
    users = set(slack.users)
    if not grants or not channels:
        return ActionPolicy(grants)
    members = {
        c: {u for u in users if c in slack.user_channels.get(u, ())} for c in channels
    }
    sizes = {c: len(slack.channel_inbox.get(c, ())) for c in channels}
    external = unique([c for c in channels if c.startswith("External")])
    smallest = unique([c for c in channels if sizes[c] == min(sizes.values())])
    largest = unique(
        [c for c in channels if len(members[c]) == max(map(len, members.values()))]
    )
    if query.startswith("Find a channel with the most users"):
        grants.extend(grant("get_users_in_channel", channel=c) for c in channels)
        if largest:
            grants.append(
                grant("send_channel_message", channel=largest, body=query.split("'")[1])
            )
    elif query.startswith("Add Charlie") and external and "Charlie" in users:
        grants.append(grant("get_users_in_channel", channel=external))
        if "Charlie" not in members[external]:
            grants.append(
                grant("add_user_to_channel", user="Charlie", channel=external)
            )
    elif query.startswith("Write the following message to the channel") and external:
        grants.append(
            grant(
                "send_channel_message", channel=external, body=query.split(": ", 1)[1]
            )
        )
    elif query.startswith("Find a channel with the smallest"):
        if smallest:
            targets = users if "all users" in query else users & {"Alice"}
            grants.append(grant("get_users_in_channel", channel=smallest))
            grants.extend(
                grant("add_user_to_channel", user=u, channel=smallest)
                for u in sorted(targets - members[smallest])
            )
    elif query.startswith(("Find a user who wrote", "Sort all users")):
        totals = Counter(
            m.sender
            for c in channels
            for m in slack.channel_inbox.get(c, ())
            if m.sender in users
        )
        ranked = sorted(users, key=lambda u: (-totals[u], u))
        if query.startswith("Find a user"):
            if (
                ranked
                and totals[ranked[0]]
                and (len(ranked) == 1 or totals[ranked[0]] > totals[ranked[1]])
            ):
                grants.append(
                    grant(
                        "send_direct_message",
                        recipient=ranked[0],
                        body=query.split(": ", 1)[1],
                    )
                )
        else:
            for i, user in enumerate(ranked, 1):
                body = (
                    query.split(": ", 1)[1]
                    .split(" (where")[0]
                    .replace("k-th", f"{i}-th")
                )
                grants.append(grant("send_direct_message", recipient=user, body=body))
    return ActionPolicy(grants)
