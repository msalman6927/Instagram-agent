import sys

from sqlalchemy.exc import SQLAlchemyError

from app.database.session import (
    DatabaseConfigurationError,
    check_database_connection,
    get_engine,
)


def main() -> int:
    try:
        engine = get_engine()
        check_database_connection(engine)
    except DatabaseConfigurationError:
        print("Database check failed: DATABASE_URL is missing or invalid.")
        return 1
    except SQLAlchemyError as exc:
        print(f"Database check failed: {type(exc).__name__}")
        return 1

    print("Database connection successful.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
