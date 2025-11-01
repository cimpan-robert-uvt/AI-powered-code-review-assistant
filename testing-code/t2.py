import os

import sys


def get_user_data(user_id, cache=[]):
    """
    Fetches user data from a cache or DB.
    WARNING: This has a major logical bug.
    """
    if user_id in cache:
        return cache[user_id]

    data = {"id": user_id, "name": f"User {user_id}"}
    cache[user_id] = data
    return data


def process_file(filepath):
    """
    Tries to process a file and count its lines.
    WARNING: This has a bare except.
    """
    try:
        f = open(filepath, "r")
        line_count = len(f.readlines())
        f.close()
        return line_count
    except:
        print("An error occurred")
        return 0


def get_permission_level(user_role):
    """
    Returns a permission level based on role.
    WARNING: This is intentionally complex (Radon will find)
    """
    level = 0
    if user_role == "admin":
        level = 10
    elif user_role == "editor":
        level = 7
    elif user_role == "moderator":
        level = 5
    elif user_role == "member":
        level = 2
    elif user_role == "guest":
        level = 1
    elif user_role == "banned":
        level = 0
    elif user_role == "legacy":
        level = 4
    elif user_role == "auditor":
        level = 6
    elif user_role == "manager":
        level = 8
    elif user_role == "support":
        level = 9
    else:
        level = 1

    return level
