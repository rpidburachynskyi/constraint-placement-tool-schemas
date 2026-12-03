from src.extract import date_token_to_pattern, extract


def ex(desc, jtype="string", name="p", req=False):
    return extract(name, {"type": jtype, "description": desc}, req)


def test_default_quoted():
    assert ex("The unit of measure (defaults to 'units' if not specified)").keywords == {"default": "units"}


def test_default_number_and_range():
    e = ex("Number of results (1-20, default 10)", "number")
    assert e.keywords == {"default": 10, "minimum": 1, "maximum": 20}


def test_default_bool():
    assert ex("Return formatted string if true. Default is true.", "boolean").keywords == {"default": True}


def test_default_unparseable_is_cue():
    e = ex("Default is the current date.")
    assert "default" not in e.keywords and "default" in e.cues


def test_enum_closed_list():
    e = ex("The card suit. Valid values include: 'spades', 'clubs', 'hearts', 'diamonds'.")
    # "include" marks the list as possibly non-exhaustive
    assert "enum" not in e.keywords and "enum" in e.cues


def test_enum_either():
    e = ex("Level of detail for the returned information, either 'summary' or 'full'.")
    assert e.keywords["enum"] == ["summary", "full"]


def test_enum_eg_rejected():
    e = ex("Type of route to use (e.g., 'fastest', 'scenic'). Default is 'fastest'.")
    assert "enum" not in e.keywords and e.keywords["default"] == "fastest"


def test_enum_can_be():
    e = ex("Phase transition. Can be 'melting', 'freezing', 'vaporization', 'condensation'.")
    assert e.keywords["enum"] == ["melting", "freezing", "vaporization", "condensation"]


def test_range_name_not_constraint():
    e = ex("The maximum depth of the tree.", "integer")
    assert e.keywords == {} and "range" in e.cues


def test_range_between_float():
    e = ex("decimal numbers between 0 and 1", "number")
    assert e.keywords == {"minimum": 0, "maximum": 1}


def test_max_chars_string():
    assert ex("Search query (max 400 chars, 50 words)").keywords == {"maxLength": 400}


def test_positive_integer():
    assert ex("Must be a positive integer.", "integer").keywords == {"minimum": 1}


def test_date_format():
    assert ex("The date in the format YYYY-MM-DD.").keywords == {"format": "date"}


def test_custom_date_pattern():
    assert ex("Date of birth, MM/DD/YYYY.").keywords == {"pattern": date_token_to_pattern("MM/DD/YYYY")}


def test_free_text_format_is_cue():
    e = ex("The city and state, e.g. New York, NY, you should format it as City, State.")
    assert e.keywords == {} and "format" in e.cues


def test_required_in_prose():
    assert ex("Required. The user id.").required is True


def test_required_already_in_schema():
    assert ex("Required. The user id.", req=True).required is None


def test_misspelled_date_token_is_cue():
    e = ex("Start of the date range in the format of MM-DD-YYY.")
    assert e.keywords == {} and "format" in e.cues


def test_format_parameter_itself():
    e = ex("Optional format of the returned date. Default is 'MM-DD-YYYY'.", name="format")
    assert e.keywords == {"default": "MM-DD-YYYY"}


def test_season_pattern():
    assert ex("Specific season in format 'YYYY-YYYY'.").keywords == {"pattern": r"^\d{4}\-\d{4}$"}


def test_array_items_range():
    e = extract("trait_values", {"type": "array", "items": {"type": "number"},
                                 "description": "List of trait values, which are decimal numbers between 0 and 1."}, False)
    assert e.keywords == {"items.minimum": 0, "items.maximum": 1}


def test_required_in_other_sense():
    assert ex("Select 'dontcare' if no specific star rating is required.").required is None


def test_iso_date_and_time():
    e = ex("The new date and time for the event in ISO-8601 format, such as '2023-04-15T13:45:00Z'.")
    assert e.keywords == {"format": "date-time"}


def test_lowercase_datetime_token():
    e = ex("The departure time in the format of 'dd/mm/yyyy HH:MM', local time.")
    assert e.keywords == {"pattern": date_token_to_pattern("dd/mm/yyyy HH:MM")}


def test_date_range_string_is_cue():
    e = ex("The date range, formatted as 'YYYY-MM-DD to YYYY-MM-DD'.")
    assert e.keywords == {} and "format" in e.cues


def test_unit_mismatch_is_cue():
    e = ex("The duration in seconds. Must not exceed 730 days and 12 hours.", "integer")
    assert e.keywords == {}


def test_sentinel_blocks_range():
    e = ex("The minimum rating on a scale from 1.0 to 5.0. Use 0 to indicate 'dontcare'.", "number")
    assert "minimum" not in e.keywords


def test_sentinel_blocks_format():
    e = ex("The date, formatted as 'YYYY-MM-DD'. If set to 'dontcare', any date is considered.")
    assert e.keywords == {}


def test_scientific_default_is_cue():
    e = ex("Relative permittivity. Default is 8.854 x 10^-12 F/m (vacuum permittivity).", "number")
    assert "default" not in e.keywords


def test_exponent_default():
    # 12.57e-7 is read whole (round 2: scientific notation is a literal); never as 12
    assert ex("The permeability. Default is 12.57e-7 (Vacuum).", "number").keywords == {"default": 12.57e-7}


def test_quoted_word_default_skipped():
    e = ex('Account alias to use (e.g., "default", "personal"). If omitted, the only account is used.')
    assert "default" not in e.keywords


def test_relative_default_is_cue():
    assert "default" not in ex("Start time as Unix timestamp (default: 1 hour ago)", "number").keywords


def test_natural_language_date_is_cue():
    e = ex('The end date. This should be in YYYY-MM-DD format or natural language, e.g. "yesterday".')
    assert e.keywords == {}


def test_date_slash_time_is_cue():
    assert ex("ISO 8601 date/time.").keywords == {}


def test_token_of_other_value():
    e = ex("Resource type. activity_archive: archived month logs (id=YYYY-MM).")
    assert e.keywords == {}


def test_conditional_min_length():
    e = ex("Summary. Minimum 100 chars (standard challenges) or 50 chars (verifiable). Max 1000 chars.")
    assert "minLength" not in e.keywords and e.keywords.get("maxLength") == 1000


def test_null_sentinel_blocks_pattern():
    e = ex("The end time, in the format 'YYYY-MM-DD HH:mm:ss'. A value of null indicates no end date filter.")
    assert e.keywords == {}


def test_conditional_required():
    assert ex("Required when target_path is inside a protected path.").required is None
    assert ex("Array of paths. Used by: set (required), add (required).", "array").required is None


def test_required_adjective():
    assert ex("Required action for this rule (e.g., 'create', 'update').").required is None


def test_conditional_default():
    assert "default" not in ex("Whether to open the UI. Defaults to true on first run.", "boolean").keywords


def test_ambiguous_default():
    assert "default" not in ex("Cap on hits (default 100 / 500)", "number").keywords


def test_default_if_not_specified_still_ok():
    assert ex("Default is 'all' if not specified.").keywords == {"default": "all"}


def test_soft_range():
    e = ex("Must be a positive integer and typically ranges from 1 to 8.", "integer")
    assert e.keywords == {"minimum": 1}


def test_iso_with_datetime_example():
    e = ex("The starting date, in ISO 8601 format (e.g., '2023-01-01T00:00:00Z').")
    assert e.keywords == {"format": "date-time"}


def test_unquoted_default_without_enum_is_not_taken():
    # decision 05.11.2026 after blind annotation: unquoted words are often descriptive ("defaults to root")
    assert ex("Network name or chain ID (default: ethereum)").keywords == {}
    assert ex("Parent folder ID (defaults to root)").keywords == {}
    assert ex("Sender email address. Falls back to the configured default sender if not provided.").keywords == {}


def test_unquoted_default_stopword():
    assert "default" not in ex("Root path (default: workspace root)").keywords
    assert "default" not in ex("Default is the current date.").keywords


def test_unquoted_default_sentence_with_enum():
    e = extract("p", {"type": "string", "enum": ["all", "a"], "description": "Maker. Default is all if not specified."}, False)
    assert e.keywords == {"default": "all"}


def test_unquoted_default_must_be_in_enum():
    e = extract("p", {"type": "string", "enum": ["smoke", "deep"], "description": "Defaults to smoke."}, False)
    assert e.keywords == {"default": "smoke"}
    e = extract("p", {"type": "string", "enum": ["a", "b"], "description": "Defaults to smoke."}, False)
    assert e.keywords == {}


def test_marked_default_boolean():
    assert ex("When true (default), check the row count.", "boolean").keywords == {"default": True}


def test_marked_default_enum():
    e = extract("p", {"type": "string", "enum": ["active", "history"], "description": "active=running (default); history=stopped"}, False)
    assert e.keywords == {"default": "active"}


def test_empty_array_default():
    e = extract("p", {"type": "array", "items": {"type": "string"}, "description": "Sub-topics. Default is empty."}, False)
    assert e.keywords == {"default": []}


def test_range_with_parentheticals():
    e = ex("Accessibility, ranging from 0.0 (most accessible) to 1.0 (least accessible).", "number")
    assert e.keywords == {"minimum": 0.0, "maximum": 1.0}


def test_uuid_format():
    assert ex("The identifier of the parent project in UUID format.").keywords == {"format": "uuid"}
    assert ex("The trace id, typically a UUID.").keywords == {}


def test_email_without_name_hint():
    assert ex("The email address of the recipient. Format should be a valid email address.", name="recipient").keywords == {"format": "email"}
    assert ex('Sender email address (e.g., "Your Name <sender@domain.com>").', name="from").keywords == {}


def test_nullable_type():
    e = extract("p", {"type": ["string", "null"], "description": "Date, YYYY-MM-DD."}, False)
    assert e.keywords == {"format": "date"}


def test_token_with_z():
    assert ex("Time in ISO-8601 format (e.g., 'YYYY-MM-DDTHH:MM:SSZ').").keywords == {"pattern": date_token_to_pattern("YYYY-MM-DDTHH:MM:SSZ")}


def test_z_example_contradicted_by_prose():
    e = ex("In ISO-8601 format (e.g., 'YYYY-MM-DDTHH:MM:SSZ'). Timezone is not included and should be specified separately.")
    assert e.keywords == {}


def test_anyof_keyword_already_present():
    node = {"anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}],
            "description": "Timestamp in ISO 8601 format, always in UTC. Example 2014-01-01T00:00:00Z"}
    assert extract("t", node, False).keywords == {}


def test_action_scoped_default():
    assert ex("[log] Max entries to return (default 100)", "number").keywords == {}
    assert ex("import_texture_batch: save imported packages immediately (default true)", "boolean").keywords == {}
    assert ex("Maximum depth. Used by: children (default: 10), file_tree (default: 5).", "number").keywords == {}


def test_template_default():
    assert ex('Label in the UI. Defaults to "CSV · {filename}".').keywords == {}


def test_typically_format():
    assert ex("Token for the page end, typically a timestamp in the format 'YYYY-MM-DDTHH:MM:SSZ'.").keywords == {}


def test_email_requires_format_statement():
    assert ex("The email address of the user to be looked up.", name="email").keywords == {}
    assert ex("Must be a valid email address.", name="to").keywords == {"format": "email"}


def test_iso_datetime_without_offset():
    assert ex("ISO 8601 datetime (e.g. '1987-07-15T14:00:00').").keywords == {}
    assert ex("ISO 8601 timestamp with offset, e.g. '2026-05-21T09:00:00+01:00'.").keywords == {"format": "date-time"}


def test_by_default_bool():
    assert ex("Optionally retrieve details, by default this is set to false.", "boolean").keywords == {"default": False}


def test_quoted_list_default():
    e = extract("f", {"type": "array", "items": {"type": "string", "enum": ["Vegetarian", "Delivery"]},
                      "description": "Extra features. default is ['Delivery']."}, False)
    assert e.keywords == {"default": ["Delivery"]}


def test_between_to():
    assert ex("Must be between 1 to 5 adults.", "integer").keywords == {"minimum": 1, "maximum": 5}


def test_round2_bugs():
    e = extract("op", {"type": "string", "enum": ["list", "get"], "description": "list or get (default: list)"}, False)
    assert e.keywords == {"default": "list"}
    assert ex("e.g. 16:9, 9:16, 1:1. Default: 16:9").keywords.get("default") != "16"
    e = extract("q", {"type": "integer", "enum": [1, 2, 3], "description": "Quantity, an integer from 1 to 3."}, False)
    assert e.keywords == {}
    assert ex("End date (YYYYMMDD or YYYY-MM-DD)").keywords == {}
    assert ex("Target date to progress the chart to (ISO 8601).").keywords == {}
    e = extract("t", {"type": "string", "enum": ["BEFORE", "AFTER"], "description": "Trigger timing (for create operation, defaults to AFTER)"}, False)
    assert e.keywords == {}
    assert ex("The folder UID. For 'create'/'update': the folder to store the rule in (required).").required is None


def test_round2_recall():
    e = extract("m", {"type": "string", "enum": ["auto", "always", "never"], "description": "JavaScript rendering mode (default: auto)"}, False)
    assert e.keywords == {"default": "auto"}
    assert ex("The price range. This is an optional parameter. Default ''").keywords == {"default": ""}
    assert ex("Relative permittivity. Default is 8.854e-12 (Vacuum Permittivity).", "number").keywords == {"default": 8.854e-12}
    assert ex("The maximum time (in minutes) it should take. Default is 60 minutes.", "integer").keywords == {"default": 60}
    assert ex("The time for the reservation in 24-hour format (e.g., '18:30' for 6:30 PM).").keywords == {"pattern": date_token_to_pattern("HH:MM")}
    assert ex("ISO 8601 date of birth.").keywords == {"format": "date"}


# round 3 (G/H/I) errors
def test_round3_such_as_format_is_example():
    ex = extract("startingAfter", {"type": "string", "description": "A server-side token that represents the start of the page, such as a timestamp in the format 'YYYY-MM-DDTHH:MM:SSZ'."}, False)
    assert "pattern" not in ex.keywords and "format" in ex.cues


def test_round3_enum_of_parameter_names():
    ex = extract("bbox", {"type": "string", "description": "The geometry to parse. Either 'location' or 'bbox' MUST be provided."}, False)
    assert "enum" not in ex.keywords
    ex = extract("topic", {"type": "string", "description": "Optional topic id. At least one of `query` or `topic` must be supplied."}, False)
    assert "enum" not in ex.keywords


def test_round3_quoted_non_default_is_not_default():
    ex = extract("voice_type", {"type": "string", "description": "Type of the voice. One of 'personal', 'community', 'default', 'workspace', 'non-default', 'non-community', 'saved'. 'non-default' is equal to all but 'default'."}, False)
    assert "default" not in ex.keywords
    assert ex.keywords["enum"][0] == "personal"
