import json
import math

import orjson


class JSONSerializer:

    @staticmethod
    def _compatible(data):

        stack = [data]

        while stack:

            value = stack.pop()
            value_type = type(value)

            if value_type is float:

                if not math.isfinite(value):
                    return False

            elif value_type is dict:

                for key, item in value.items():

                    if type(key) is not str:
                        return False

                    stack.append(item)

            elif value_type in (list, tuple):

                stack.extend(value)

            elif value_type is int:

                if not -(2**63) <= value < 2**64:
                    return False

            elif value_type in (str, bool, type(None)):

                continue

            else:

                return False

        return True


    @classmethod
    def dumps(cls, data):

        if cls._compatible(data):

            try:

                return orjson.dumps(data), "orjson"

            except (
                orjson.JSONEncodeError,
                OverflowError
            ):

                pass

        return (
            json.dumps(
                data,
                default=str
            ).encode("utf-8"),
            "json-fallback"
        )


    @classmethod
    def write(cls, path, data):


        payload, _ = cls.dumps(data)


        path.write_bytes(payload)




        return len(payload)
